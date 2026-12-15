import io
import json
import re
import shutil
import tarfile
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from torch.utils.data import Dataset
from vo.config import project_dir, data_dir, orig_h, orig_w, img_h, img_w, img_scale, design_gaps
from vo.geometry import poses_from_rows, t_ned_cam,relative_pose_np, intrinsics, scale_intrinsics,resized_to_orig, orig_to_resized, patch_centers


# images
def load_rgb(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    assert img is not None, path
    return np.ascontiguousarray(img[:, :, ::-1])

def to_model_size(img):
    if img.shape[:2] == (img_h, img_w):
        return img
    return cv2.resize(img, (img_w, img_h), interpolation=cv2.INTER_AREA)

def img_to_tensor(img):
    return torch.from_numpy(img).permute(2, 0, 1).float()/255.0


# tartanair download from hugging face
ta_root = data_dir / 'tartanair'
ta_zips = data_dir / 'tartanair_zips'
ta_k = intrinsics(320.0, 320.0, 320.0, 240.0)
hf_repo = 'theairlabcmu/tartanair'

def ta_zip(env, difficulty, kind='image_left'):
    path = hf_hub_download(hf_repo, filename=f'{env}/{difficulty}/{kind}.zip', repo_type='dataset', local_dir=ta_zips)
    return Path(path)

traj_re = re.compile(r'^P\d{3}$')

def split_member(name):
    # splits a zip member name into trajectory and relative path
    parts = name.split('/')
    for k, p in enumerate(parts):
        if traj_re.match(p):
            return p, '/'.join(parts[k + 1:])
    return None, None

def ta_trajs_in_zip(zip_path):
    with zipfile.ZipFile(zip_path) as zf:
        return sorted({t for t, rel in map(split_member, zf.namelist()) if t})

def ta_extract(zip_path, env, difficulty, trajs):
    trajs = set(trajs)
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            traj, rel = split_member(info.filename)
            if traj not in trajs or not rel:
                continue
            dest = ta_root / env / difficulty / traj / rel
            is_depth = rel.endswith('_depth.npy')
            if dest.exists() and (is_depth or dest.stat().st_size == info.file_size):
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            if is_depth:
                d = np.load(io.BytesIO(zf.read(info)))
                np.save(dest, d[::2, ::2].astype(np.float16))
            else:
                with zf.open(info) as src, open(dest, 'wb') as dst:
                    shutil.copyfileobj(src, dst)


# data to use
ta_sources = [('office', 'Easy'), ('office', 'Hard'),('carwelding','Easy'), ('carwelding', 'Hard'), ('office2', 'Easy'), ('office2', 'Hard'), ('hospital', 'Hard')]
val_source = ('office', 'Easy')

# copy
ta_small = data_dir / 'tartanair_small'
small_tar = project_dir / 'tartanair_small.tar'
small_json = project_dir / 'tartanair_small.json'

def prepare_tartanair():
    if small_json.exists():
        m = json.loads(small_json.read_text())
        ta_train, ta_val = [tuple(x) for x in m['train']], [tuple(x) for x in m['val']]
        if not (ta_small / 'done').exists():
            local_tar = data_dir / 'tartanair_small.tar'
            shutil.copyfile(small_tar, local_tar)
            with tarfile.open(local_tar) as tf:
                tf.extractall(data_dir, filter='data')
            local_tar.unlink()
            (ta_small / 'done').touch()
        return ta_train, ta_val

    ta_train, ta_val = [], []
    for env, diff in ta_sources:
        z = ta_zip(env, diff, 'image_left')
        trajs = ta_trajs_in_zip(z)
        val = [trajs[-1]] if (env, diff) == val_source else []
        train = [t for t in trajs if t not in val]
        ta_extract(z, env, diff, train + val)
        z.unlink()
        zd = ta_zip(env, diff, 'depth_left')
        ta_extract(zd, env, diff, train + val)
        zd.unlink()
        ta_train += [(env, diff, t) for t in train]
        ta_val += [(env, diff, t) for t in val]

    # build the compact copy from the full download and save it
    def convert(job):
        src, dst = job
        if dst.exists():
            return
        if src.suffix == '.png':
            img = cv2.imread(str(src), cv2.IMREAD_COLOR)
            img = cv2.resize(img, (img_w, img_h), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        else:
            d = np.load(src).astype(np.float32)
            cv2.imwrite(str(dst), np.clip(np.nan_to_num(d)*1000, 0, 65535).round().astype(np.uint16))
    jobs = []
    for e, d, t in ta_train + ta_val:
        src_dir, dst_dir = ta_root / e / d / t, ta_small / e / d / t
        (dst_dir / 'image_left').mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src_dir / 'pose_left.txt', dst_dir / 'pose_left.txt')
        jobs += [(p, dst_dir / 'image_left' / (p.stem + '.jpg')) for p in sorted((src_dir / 'image_left').glob('*.png'))]
        if (src_dir / 'depth_left').exists():
            (dst_dir / 'depth_left').mkdir(exist_ok=True)
            jobs += [(p, dst_dir / 'depth_left' / (p.stem + '.png')) for p in sorted((src_dir / 'depth_left').glob('*.npy'))]
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(convert, jobs))
    with tarfile.open(small_tar, 'w') as tf:
        tf.add(ta_small, arcname='tartanair_small')
    small_json.write_text(json.dumps({'train': ta_train, 'val': ta_val}))
    (ta_small / 'done').touch()

    return ta_train, ta_val

# tartanair trajectories
class TartanTrajectory:
    def __init__(self, traj_dir):
        self.dir = Path(traj_dir)
        self.images = sorted((self.dir / 'image_left').glob('*.jpg'))
        rows = np.loadtxt(self.dir / 'pose_left.txt')
        assert len(rows) == len(self.images), (len(rows), len(self.images))
        self.T_w_c = poses_from_rows(rows) @ t_ned_cam
        self.K = ta_k

    def __len__(self):
        return len(self.images)


    def image(self, i):
        return to_model_size(load_rgb(self.images[i]))

    def depth(self, i):
        p = self.dir / 'depth_left' / f'{i:06d}_left_depth.png'
        return cv2.imread(str(p), cv2.IMREAD_UNCHANGED).astype(np.float32)/1000.0


# tum RGB-D
tum_root = data_dir / 'tum'
tum_sequences = {
    'fr1_xyz': 'freiburg1/rgbd_dataset_freiburg1_xyz',
    'fr1_desk': 'freiburg1/rgbd_dataset_freiburg1_desk',
    'fr1_room': 'freiburg1/rgbd_dataset_freiburg1_room',
}

# fx fy cx cy and distortion of the color camera from the TUM website
tum_calib = {
    'fr1': (517.3, 516.5, 318.6, 255.3, [0.2624, -0.9531, -0.0054, 0.0026, 1.1633]),
}

def tum_download(name):
    path = tum_sequences[name]
    seq_dir = tum_root / path.split('/')[-1]
    if seq_dir.exists():
        return seq_dir
    tum_root.mkdir(parents=True, exist_ok=True)
    tgz = tum_root / (path.split('/')[-1] + '.tgz')
    urllib.request.urlretrieve(f'https://cvg.cit.tum.de/rgbd/dataset/{path}.tgz', tgz)
    with tarfile.open(tgz) as tf:
        tf.extractall(tum_root, filter='data')
    tgz.unlink()
    return seq_dir

def read_tum_list(path):
    out = []
    for line in open(path):
        if line.startswith('#') or not line.strip():
            continue
        parts = line.split()
        out.append((float(parts[0]), parts[1:]))
    return out

class TUMSequence:
    def __init__(self, name, max_dt=0.02):
        self.name = name
        self.dir = tum_download(name)
        fx, fy, cx, cy, dist = tum_calib[name[:3]]
        self.K = intrinsics(fx, fy, cx, cy)
        self.dist = np.array(dist)
        rgb = read_tum_list(self.dir / 'rgb.txt')
        gt = read_tum_list(self.dir / 'groundtruth.txt')
        gt_t = np.array([t for t, vals in gt])
        gt_rows = np.array([[float(v) for v in vals] for t, vals in gt])
        self.images, rows, self.timestamps = [], [], []
        for t, (fname,) in rgb:
            k = np.searchsorted(gt_t, t)
            cands = [c for c in (k - 1, k) if 0 <= c < len(gt_t)]
            best = min(cands, key=lambda c: abs(gt_t[c] - t))
            if abs(gt_t[best] - t) < max_dt:
                self.images.append(self.dir / fname)
                rows.append(gt_rows[best])
                self.timestamps.append(t)
        self.T_w_c = poses_from_rows(np.array(rows)) # tum poses are already in the optical frame
        dep = read_tum_list(self.dir / 'depth.txt')
        dep_t = np.array([t for t, name in dep])
        self.depth_paths = []
        for t in self.timestamps:
            k = int(np.abs(dep_t - t).argmin())
            self.depth_paths.append(self.dir / dep[k][1][0] if abs(dep_t[k]-t) < 0.03 else None)

    def __len__(self):
        return len(self.images)


    def image(self, i):
        img = load_rgb(self.images[i])
        return to_model_size(cv2.undistort(img, self.K, self.dist))

    def depth(self, i):
        p = self.depth_paths[i]
        if p is None:
            return np.zeros((orig_h, orig_w), np.float32)
        return cv2.imread(str(p), cv2.IMREAD_UNCHANGED).astype(np.float32)/5000.0

def load_tum(names=tuple(tum_sequences)):
    return {n: TUMSequence(n) for n in names}

# frame pairs
class PairDataset(Dataset):
    # frame pairs (i i+gap) from one or more trajectories returns images in [0 1] at modell size
    # the intrinsics of the resized image the original intrinsics and the relative pose T_21
    def __init__(self, trajectories, gaps=design_gaps, stride=1, with_depth=False):
        self.trajs = trajectories
        self.with_depth = with_depth
        self.items = [(k, i, i + g) for k, tr in enumerate(trajectories)
                      for g in gaps for i in range(0, len(tr) - g, stride)]

    def __len__(self):
        return len(self.items)


    def __getitem__(self, idx):
        k, i, j = self.items[idx]
        tr = self.trajs[k]
        out = {
            'img1': img_to_tensor(tr.image(i)),
            'img2': img_to_tensor(tr.image(j)),
            'K': torch.from_numpy(scale_intrinsics(tr.K, img_scale)).float(),
            'K_orig': torch.from_numpy(tr.K).float(),
            'T21': torch.from_numpy(relative_pose_np(tr.T_w_c[i], tr.T_w_c[j])).float(),
            'gap': j-i,
        }
        if self.with_depth:
            out['depth1'] = torch.from_numpy(tr.depth(i))
            out['depth2'] = torch.from_numpy(tr.depth(j))
        return out

def load_tartanair():
    ta_train, ta_val = prepare_tartanair()
    ta_train_trajs = [TartanTrajectory(ta_small/e/d/t) for e, d, t in ta_train]
    ta_val_trajs = [TartanTrajectory(ta_small/e/d/t) for e, d, t in ta_val]
    return ta_train_trajs, ta_val_trajs, ta_val

# ground truth matches from depth and pose
def gt_patch_matches(depth1, T21, K_orig, depth2=None, occ_tol=0.1, max_depth=50.0, scale=img_scale):
    # where each patch center of frame 1 lands in frame 2 (p2) and whether that match is real (valid)
    B, dev = depth1.shape[0], depth1.device
    Hd, Wd = depth1.shape[-2:]
    sx, sy = Wd / orig_w, Hd / orig_h
    p1 = patch_centers(dev)
    p1o = resized_to_orig(p1, scale)
    u = ((p1o[:, 0] + 0.5) * sx-0.5).round().long().clamp(0, Wd-1)
    v = ((p1o[:, 1] + 0.5) * sy-0.5).round().long().clamp(0, Hd-1)
    Z1 = depth1[:, v, u]
    homo = torch.cat([p1o, torch.ones_like(p1o[:, :1])], -1)
    rays = torch.einsum('bij,nj->bni', torch.linalg.inv(K_orig), homo)
    X1 = rays * Z1[..., None]
    X2 = torch.einsum('bij,bnj->bni', T21[:, :3, :3], X1) + T21[:, None, :3, 3]
    Z2 = X2[..., 2]
    proj = torch.einsum('bij,bnj->bni', K_orig, X2)
    p2o = proj[..., :2] / proj[..., 2:].clamp(min=1e-6)
    valid = ((Z1 > 0.05) & (Z1 < max_depth) & (Z2 > 0.05)&(p2o[..., 0] >= 0)&(p2o[..., 0] <= orig_w-1) &
             (p2o[..., 1] >= 0)&(p2o[..., 1] <= orig_h-1))
    if depth2 is not None:
        u2 = ((p2o[..., 0] +0.5) * sx-0.5).round().long().clamp(0, Wd-1)
        v2 = ((p2o[..., 1] +0.5) * sy-0.5).round().long().clamp(0, Hd-1)
        D2 = depth2[torch.arange(B, device=dev)[:, None], v2, u2]
        valid &= (D2 - Z2).abs() < occ_tol * Z2
    return p1, orig_to_resized(p2o, scale), valid


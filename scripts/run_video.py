import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ['MPLBACKEND'] = 'Agg'

import argparse
import subprocess

import cv2
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from vo.config import torch_device, project_dir, data_dir, results_dir, img_h, img_w
from vo.geometry import centers
from vo.data import PairDataset
from vo.model import load_predictor
from vo.scale_head import scale_base, load_scale_head, geometry_features
from vo.odometry import tum_pose, chain
from vo.slam import find_loops, slam
from vo.video import crop_4_3, video_info, extract_frames, phone_intrinsics, VideoSequence
from vo.plots import save_fig

parser = argparse.ArgumentParser()
parser.add_argument('--video', default='demo_video.mp4', help='file name inside the project folder')
parser.add_argument('--name', default='video', help='prefix of the output files')
parser.add_argument('--title', default='apartment')
parser.add_argument('--focal', type=float, default=23, help='35 mm equivalent focal length of the phone camera')
parser.add_argument('--speed', type=float, default=2.0, help='playback speed of the demo video (2 = twice as fast)')
args = parser.parse_args()
video_path = project_dir / args.video
video_tag = f'{video_path.stem}_{video_path.stat().st_size}'
video_frames_dir = data_dir / f'{video_tag}_frames'

width_px, height_px, fps = video_info(video_path)
video_step = max(1, round(fps / 3))
extract_frames(video_path, video_frames_dir, video_step)
k_video = phone_intrinsics(args.focal, width_px, height_px)
video_seq = VideoSequence(video_frames_dir, k_video)

scale_head = load_scale_head()
pred_v3 = load_predictor(scale_base)
video_rel, video_len, video_inl = [], [], []
with torch.no_grad():
    for b in DataLoader(PairDataset([video_seq], gaps=(1,), stride=1), batch_size=8, num_workers=2):
        img1, img2, K = b['img1'].to(torch_device), b['img2'].to(torch_device), b['K'].to(torch_device)
        with torch.autocast(torch_device.type, dtype=torch.float16, enabled=torch_device.type == 'cuda'):
            out = pred_v3(img1, img2)
        sol = tum_pose(centers.expand(len(img1), -1, -1), out['p2'].float(), out['conf'].float(), K)
        video_rel += [(R.cpu().double().numpy(), t.cpu().double().numpy()) for R, t in zip(sol['R'], sol['t'])]
        video_inl += sol['inliers'].sum(1).tolist()
        feats, ransac_sol = geometry_features(out, K)
        video_len += scale_head(out['f1'].float(), out['f2'].float(), feats).exp().tolist()

video_est = chain(video_rel, video_len, np.eye(4))
video_r = {'rel': video_rel, 'pred_len': video_len, 'est_head': video_est}
video_loops, n_cand = find_loops(video_seq, list(range(len(video_seq))), pred_v3, scale_head)
video_slam, video_kept = slam(video_r, video_loops, video_len, video_est, 'head')

print(f'steps {len(video_rel)}, median inliers {np.median(video_inl):.0f}, steps with < 100 inliers {np.sum(np.array(video_inl) < 100)}, '
      f'loops kept {len(video_kept)}')

# top view of the trajectory with example frames
show_k = np.linspace(0, len(video_seq) - 1, 6).astype(int)
fig = plt.figure(figsize=(18, 7))
grid = fig.add_gridspec(2, 5)
ax = fig.add_subplot(grid[:, :2])
for T, label in ((video_est, 'odometry (scale head)'), (video_slam, 'with loop closure')):
    ax.plot(T[:, 0, 3], T[:, 2, 3], label=label)
for n, l in enumerate(video_kept):
    j, i = l[0], l[1]
    ax.plot(video_est[[j, i], 0, 3], video_est[[j, i], 2, 3], c='hotpink', lw=1.2, ls='--', alpha=0.9,
            label='loop, same place seen twice' if n == 0 else None)
weak = np.where(np.array(video_inl) < 100)[0] + 1
ax.scatter(video_est[weak, 0, 3], video_est[weak, 2, 3], c='k', s=12, zorder=3, label='step with < 100 inliers')
ax.scatter(video_slam[0, 0, 3], video_slam[0, 2, 3], c='g', s=60, zorder=3, label='start')
ax.scatter(video_slam[-1, 0, 3], video_slam[-1, 2, 3], c='r', s=60, zorder=3, label='end')
for n, k in enumerate(show_k):
    ax.annotate(str(n + 1), (video_slam[k, 0, 3], video_slam[k, 2, 3]), fontsize=12, weight='bold')
ax.set_xlabel('x (m, up to scale)')
ax.set_ylabel('z (m, up to scale)')
ax.set_aspect('equal')
ax.grid(alpha=0.3)
ax.legend()
ax.set_title(f'{args.title}: {len(video_kept)} loops kept')
for n, k in enumerate(show_k):
    a = fig.add_subplot(grid[n // 3, 2 + n % 3])
    a.imshow(video_seq.image(k))
    a.set_title(f'{n + 1}: t = {k * video_step / fps:.0f} s')
    a.axis('off')
plt.tight_layout()
save_fig(f'{args.name}_trajectory')

# demo video
all_frames_dir = data_dir / f'{video_tag}_all_frames'
if not all_frames_dir.exists():
    all_frames_dir.mkdir(parents=True)
    vf = f'{crop_4_3},scale={2 * img_w}:{2 * img_h}'
    subprocess.run(['ffmpeg', '-v', 'error', '-i', str(video_path), '-vf', vf, '-q:v', '3', str(all_frames_dir / '%05d.jpg')], check=True)
all_frames = sorted(all_frames_dir.glob('*.jpg'))
panel_h, panel_w = 2 * img_h, 2 * img_w
xz = video_est[:, [0, 2], 3]
lo, hi = xz.min(0), xz.max(0)
s = 0.85 * min(panel_w / max(hi[0] - lo[0], 1e-6), panel_h / max(hi[1] - lo[1], 1e-6))
mid = (lo + hi) / 2
def to_px(p):
    return np.stack([panel_w / 2 + s * (p[..., 0] - mid[0]), panel_h / 2 - s * (p[..., 1] - mid[1])], -1)
path_px = to_px(xz)
weak_set = set((np.where(np.array(video_inl) < 100)[0] + 1).tolist())

demo_path = results_dir / f'{args.name}_demo.mp4'
enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{2 * panel_w}x{panel_h}',
                        '-r', f'{fps:.3f}', '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '23', '-pix_fmt', 'yuv420p',
                        str(demo_path)], stdin=subprocess.PIPE)
n_key = len(video_est) - 1
for f in np.arange(0, len(all_frames), args.speed).astype(int):
    k = min(f / video_step, n_key)
    k0 = int(k)
    k1 = min(k0 + 1, n_key)
    dot = path_px[k0] + (k - k0) * (path_px[k1] - path_px[k0])
    panel = np.full((panel_h, panel_w, 3), 255, np.uint8)
    pts = np.vstack([path_px[:k0 + 1], dot[None]]).round().astype(np.int32)
    cv2.polylines(panel, [pts], False, (180, 119, 31), 3, cv2.LINE_AA)
    for j in range(1, k0 + 1):
        if j in weak_set:
            cv2.circle(panel, tuple(path_px[j].round().astype(int)), 4, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(panel, tuple(path_px[0].round().astype(int)), 8, (0, 160, 0), -1, cv2.LINE_AA)
    cv2.circle(panel, tuple(dot.round().astype(int)), 10, (0, 0, 220), -1, cv2.LINE_AA)
    cv2.putText(panel, f't = {f / fps:4.1f} s', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (60, 60, 60), 2, cv2.LINE_AA)
    cv2.putText(panel, 'trajectory (top view)', (20, panel_h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (60, 60, 60), 2, cv2.LINE_AA)
    left = cv2.imread(str(all_frames[f]), cv2.IMREAD_COLOR)
    enc.stdin.write(np.hstack([left, panel]).tobytes())
enc.stdin.close()
enc.wait()

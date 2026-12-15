import numpy as np
import torch
from torch.utils.data import DataLoader
from vo.config import torch_device, tum_gap
from vo.geometry import centers, relative_pose_np, rot_angle_np
from vo.data import PairDataset
from vo.solver import ransac_pose
from vo.scale_head import geometry_features

tum_pose = lambda p1, p2, c, K: ransac_pose(p1, p2, c, K, thresh_px=1.0)

def umeyama(src, dst):
    # similarity s R t that best aligns src to dst
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd(xd.T @ xs / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / ((xs ** 2).sum() / len(src))
    return s, R, mu_d - s * R @ mu_s

def ate(est_pos, gt_pos):
    s, R, t = umeyama(est_pos, gt_pos)
    aligned = (s * (R @ est_pos.T)).T + t
    return float(np.sqrt(((aligned - gt_pos) ** 2).sum(1).mean())), aligned

def chain(rel, step_lengths, T0):
    T = [T0]
    for (R, t), L in zip(rel, step_lengths):
        T21 = np.eye(4)
        T21[:3, :3] = R
        T21[:3, 3] = t * L
        T.append(T[-1] @ np.linalg.inv(T21)) # T_w_c2 = T_w_c1 @ inv(T_21)
    return np.stack(T)

@torch.no_grad()
def run_vo(predict, seq, gap=tum_gap, pose_fn=tum_pose, scale_head=None):
    ds = PairDataset([seq], gaps=(gap,), stride=gap)
    rel, pred_len = [], []
    for b in DataLoader(ds, batch_size=8, num_workers=2):
        img1, img2, K = b['img1'].to(torch_device), b['img2'].to(torch_device), b['K'].to(torch_device)
        with torch.autocast(torch_device.type, dtype=torch.float16, enabled=torch_device.type == 'cuda'):
            out = predict(img1, img2)
        sol = pose_fn(centers.expand(len(img1), -1, -1), out['p2'].float(), out['conf'].float(), K)
        rel += [(R.cpu().double().numpy(), t.cpu().double().numpy()) for R, t in zip(sol['R'], sol['t'])]
        if scale_head is not None:
            feats, ransac_sol = geometry_features(out, K)
            pred_len += scale_head(out['f1'].float(), out['f2'].float(), feats).exp().tolist()
    frames = [0] + [j for k, i, j in ds.items]
    gt = seq.T_w_c[frames]
    gt_rel = [relative_pose_np(gt[k], gt[k + 1]) for k in range(len(rel))]
    rot_err = [rot_angle_np(R.T @ g[:3, :3]) for (R, t), g in zip(rel, gt_rel)]
    dir_err = [np.degrees(np.arccos(np.clip(t @ g[:3, 3] / (np.linalg.norm(g[:3, 3]) + 1e-12), -1, 1)))
               for (R, t), g in zip(rel, gt_rel)]
    true_len = [np.linalg.norm(g[:3, 3]) for g in gt_rel]
    est_oracle = chain(rel, true_len, gt[0])
    est_unit = chain(rel, np.ones(len(rel)), gt[0])
    ate_oracle, aligned_oracle = ate(est_oracle[:, :3, 3], gt[:, :3, 3])
    ate_unit, aligned_unit = ate(est_unit[:, :3, 3], gt[:, :3, 3])
    extra = {'rel': rel, 'true_len': true_len, 'gt_T': gt, 'est_oracle': est_oracle}
    if scale_head is not None:
        est_head = chain(rel, pred_len, gt[0])
        extra['ate_head'], extra['aligned_head'] = ate(est_head[:, :3, 3], gt[:, :3, 3])
        extra['pred_len'], extra['est_head'] = pred_len, est_head
        extra['len_ratio'] = np.array(pred_len) / np.maximum(np.array(true_len), 1e-6)
    return {**extra, 'rot': np.median(rot_err), 'dir': np.median(dir_err), 'ate_oracle': ate_oracle, 'ate_unit': ate_unit,
            'rot_steps': np.array(rot_err), 'dir_steps': np.array(dir_err), 'frames': frames,
            'gt': gt[:, :3, 3], 'aligned_oracle': aligned_oracle, 'aligned_unit': aligned_unit,
            'length': float(np.sum(true_len)), 'n_steps': len(rel)}

# experiments with frozen DINOv2

import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ['MPLBACKEND'] = 'Agg'

import math

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from vo.config import torch_device, patch, n_patches, design_gaps
from vo.geometry import centers, relative_pose_np, rotation_error_deg, direction_error_deg
from vo.data import load_tartanair, load_tum, PairDataset, gt_patch_matches
from vo.model import dino_tokens, nn_matches
from vo.solver import solve_pose
from vo.plots import show_matches

ta_train_trajs, ta_val_trajs, ta_val = load_tartanair()
tum_seqs = load_tum()

# validation pairs with small gaps
val_ds = PairDataset(ta_val_trajs, gaps=design_gaps, stride=10, with_depth=True)
# a fixed subset of about 64 validation pairs
val_loader = DataLoader(Subset(val_ds, list(range(0, len(val_ds), max(1, len(val_ds) // 64)))), batch_size=16, num_workers=2)

# see the ground-truth matches on one pair
b = val_ds[len(val_ds) // 2]
p1, p2, valid = gt_patch_matches(b['depth1'][None], b['T21'][None], b['K_orig'][None], b['depth2'][None])
v = valid[0]
show_matches(b['img1'].permute(1, 2, 0).numpy(), b['img2'].permute(1, 2, 0).numpy(),
             p1[v].numpy(), p2[0, v].numpy(), title=f'ground-truth patch matches (gap {b["gap"]}), {v.sum()} valid of {n_patches}', name='gt_matches')

# layer comparison frozen DINOv2 with nearest neighbor matches
compare_layers = (2, 3, 4, 5, 7, 9, 11)
stats = {l: {'acc_patch': [], 'acc_half': [], 'mutual_prec': [], 'rot': [], 'dir': []} for l in compare_layers}

with torch.no_grad():
    for b in val_loader:
        img1, img2 = b['img1'].to(torch_device), b['img2'].to(torch_device)
        p1, p2_gt, valid = gt_patch_matches(b['depth1'].to(torch_device), b['T21'].to(torch_device), b['K_orig'].to(torch_device), b['depth2'].to(torch_device))
        t1, t2 = dino_tokens(img1, compare_layers), dino_tokens(img2, compare_layers)
        R_gt, t_gt = b['T21'][:, :3, :3].to(torch_device), F.normalize(b['T21'][:, :3, 3], dim=-1).to(torch_device)
        for l in compare_layers:
            nn12, mutual, S = nn_matches(t1[l], t2[l])
            p2 = centers[nn12]
            err = (p2 - p2_gt).norm(dim=-1)
            stats[l]['acc_patch'].append(((err < patch) & valid).sum().item() / valid.sum().item())
            stats[l]['acc_half'].append(((err < patch / 2) & valid).sum().item() / valid.sum().item())
            stats[l]['mutual_prec'].append(((err < patch) & valid & mutual).sum().item() / max(1, (valid & mutual).sum().item()))
            res = solve_pose(p1.expand(len(p2), -1, -1), p2, mutual.float(), b['K'].to(torch_device))
            stats[l]['rot'] += rotation_error_deg(res['R'], R_gt).tolist()
            stats[l]['dir'] += direction_error_deg(res['t'], t_gt).tolist()

print(pd.DataFrame({l: {'acc <14px': np.mean(s['acc_patch']), 'acc <7px': np.mean(s['acc_half']), 'mutual prec': np.mean(s['mutual_prec']),
                        'rot': np.median(s['rot']), 'dir': np.median(s['dir'])} for l, s in stats.items()}).T.round(3))

# frozen DINOv2 mutual matches on one pair green = correct red = wrong
best_layer = max(compare_layers, key=lambda l: np.mean(stats[l]['acc_patch']))
b = val_ds[len(val_ds) // 3]
with torch.no_grad():
    f1 = dino_tokens(b['img1'][None].to(torch_device), (best_layer,))[best_layer]
    f2 = dino_tokens(b['img2'][None].to(torch_device), (best_layer,))[best_layer]
    nn12, mutual, S = nn_matches(f1, f2)
    p1, p2_gt, valid = gt_patch_matches(b['depth1'][None].to(torch_device), b['T21'][None].to(torch_device), b['K_orig'][None].to(torch_device), b['depth2'][None].to(torch_device))
p2 = centers[nn12[0]]
m = (mutual[0] & valid[0]).cpu()
ok = ((p2 - p2_gt[0]).norm(dim=-1) < patch).cpu()
colors = np.where(ok[m].numpy(), 'lime', 'red')
show_matches(b['img1'].permute(1, 2, 0).numpy(), b['img2'].permute(1, 2, 0).numpy(),
             p1.cpu()[m].numpy(), p2.cpu()[m].numpy(), color=colors,
             title=f'frozen DINOv2 layer {best_layer}, mutual nearest neighbors (gap {b["gap"]})', name='dino_matches')

# experiment A how precise must the matches be?
g = torch.Generator().manual_seed(0)
settings = ['exact', 1, 2, 3, 5, 7, 'snap to patch center']
res_A = {setting: {gp: {'rot': [], 'dir': []} for gp in design_gaps} for setting in settings}
for b in val_loader:
    p1, p2_gt, valid = gt_patch_matches(b['depth1'], b['T21'], b['K_orig'], b['depth2'])
    R_gt, t_gt = b['T21'][:, :3, :3], F.normalize(b['T21'][:, :3, 3], dim=-1)
    for setting in settings:
        if setting == 'exact':
            p2 = p2_gt
        elif setting == 'snap to patch center':
            p2 = centers.cpu()[torch.cdist(p2_gt, centers.cpu()[None].expand(len(p2_gt), -1, -1)).argmin(-1)]
        else:
            ang = torch.rand(p2_gt.shape[:2], generator=g) * 2 * math.pi
            p2 = p2_gt + setting * torch.stack([ang.cos(), ang.sin()], -1)
        res = solve_pose(p1.expand(len(p2), -1, -1), p2, valid.float(), b['K'])
        re, de = rotation_error_deg(res['R'], R_gt), direction_error_deg(res['t'], t_gt)
        for k, gp in enumerate(b['gap'].tolist()):
            res_A[setting][gp]['rot'].append(re[k].item())
            res_A[setting][gp]['dir'].append(de[k].item())

print(pd.DataFrame({(setting if isinstance(setting, str) else f'{setting} px'): {f'gap {gp}': np.median(res_A[setting][gp]['dir']) for gp in design_gaps}
                    for setting in settings}).T.round(2))

# how much the camera moves between frames
def motion_stats(traj, gaps, n_pairs=150, use_depth=True, seed=0):
    rng = np.random.default_rng(seed)
    K = torch.from_numpy(traj.K).float()[None]
    rows = []
    for g in gaps:
        n = len(traj) - g
        idx = rng.choice(n, size=min(n_pairs, n), replace=False)
        trans, rot, pix, vis = [], [], [], []
        for i in idx:
            T = relative_pose_np(traj.T_w_c[i], traj.T_w_c[i + g])
            trans.append(np.linalg.norm(T[:3, 3]) * 100)
            rot.append(np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1))))
            if use_depth:
                d1 = torch.from_numpy(traj.depth(i))[None]
                p1, p2, valid = gt_patch_matches(d1, torch.from_numpy(T).float()[None], K)
                inside = (d1[0] > 0).float().mean().item() > 0.3
                if inside and valid[0].sum() > 20:
                    pix.append((p2[0, valid[0]] - p1[valid[0]]).norm(dim=-1).median().item())
                    vis.append(valid[0].float().mean().item())
        rows.append((g, np.median(trans), np.median(rot),
                     np.median(pix) if pix else float('nan'), np.median(vis) if vis else float('nan')))
    return rows

def print_motion(name, rows):
    print(f'\n{name}')
    print(pd.DataFrame(rows, columns=['gap', 'move cm', 'rotation', 'pixel motion', 'overlap']).set_index('gap').round(2))

motion_gaps = (1, 2, 4, 6, 8, 10, 15, 20)
print_motion(f'TartanAir val {"/".join(ta_val[0])}', motion_stats(ta_val_trajs[0], motion_gaps))
for name, seq in tum_seqs.items():
    print_motion(f'TUM {name}', motion_stats(seq, motion_gaps))

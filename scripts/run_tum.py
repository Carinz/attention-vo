# tum evaluation and slam
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ['MPLBACKEND'] = 'Agg'

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from vo.config import torch_device, ckpt_dir, tum_gap
from vo.geometry import rot_angle_np
from vo.data import load_tum, PairDataset, gt_patch_matches
from vo.model import load_predictor, predict_dino_baseline
from vo.scale_head import scale_base, load_scale_head
from vo.odometry import run_vo, ate
from vo.evaluation import tum_match_diagnosis
from vo.slam import find_loops, slam
from vo.plots import save_fig, show_matches

tum_seqs = load_tum()
scale_head = load_scale_head()
predictors = {'frozen DINO argmax': predict_dino_baseline}
for name in ('matcher_v1', 'matcher_v2_depth', 'matcher_v3_refine'):
    if (ckpt_dir / f'{name}.pt').exists():
        predictors[name] = load_predictor(name)

# visual odometry on TUM and ATE
tum_results = {}
for seq_name, seq in tum_seqs.items():
    for model_name, pred in predictors.items():
        sh = scale_head if model_name == scale_base else None
        tum_results[(seq_name, model_name)] = run_vo(pred, seq, scale_head=sh)

print(pd.DataFrame({key: {'rot': r['rot'], 'dir': r['dir'], 'ATE unit cm': 100 * r['ate_unit'],
                          'ATE scale head cm': 100 * r.get('ate_head', np.nan), 'ATE oracle cm': 100 * r['ate_oracle']}
                    for key, r in tum_results.items()}).T.round(1))

# trajectories top view
show_models = [m for m in ('frozen DINO argmax', 'matcher_v3_refine') if m in predictors]
fig, axs = plt.subplots(1, len(tum_seqs), figsize=(6 * len(tum_seqs), 5))
for ax, seq_name in zip(np.atleast_1d(axs), tum_seqs):
    gt = tum_results[(seq_name, show_models[0])]['gt']
    a, b2 = np.argsort(gt.std(0))[::-1][:2]
    ax.plot(gt[:, a], gt[:, b2], 'k-', lw=2, label='ground truth')
    for m in show_models:
        r = tum_results[(seq_name, m)]
        ax.plot(r['aligned_oracle'][:, a], r['aligned_oracle'][:, b2], label=f'{m} (oracle step length)')
        if 'aligned_head' in r:
            ax.plot(r['aligned_head'][:, a], r['aligned_head'][:, b2], label=f'{m} (scale head)')
        else:
            ax.plot(r['aligned_unit'][:, a], r['aligned_unit'][:, b2], '--', alpha=0.7, label=f'{m} (unit steps)')
    ax.set_title(seq_name)
    ax.set_aspect('equal')
    ax.grid(alpha=0.3)
np.atleast_1d(axs)[0].legend(fontsize=8)
plt.tight_layout()
save_fig('tum_trajectories')

diag_models = {m: predictors[m] for m in ('frozen DINO argmax', 'matcher_v3_refine') if m in predictors}
diag = {}
for seq_name, seq in tum_seqs.items():
    for m, pred in diag_models.items():
        r, n = tum_match_diagnosis(pred, seq)
        diag[(seq_name, m)] = {'<4px': r['acc4'], 'top200 <4px': r['top_acc4'], 'rot': r['rot_net'], 'dir': r['dir_net']}
print(pd.DataFrame(diag).T.round(2))

# the 150 most confident matches on TUM pairs green = within 4 px red = wrong gray = no depth
pred = predictors['matcher_v3_refine']
for seq_name, seq in tum_seqs.items():
    ds = PairDataset([seq], gaps=(tum_gap,), stride=tum_gap, with_depth=True)
    k = len(ds) // 2
    b = ds[k]
    with torch.no_grad(), torch.autocast(torch_device.type, dtype=torch.float16, enabled=torch_device.type == 'cuda'):
        out = pred(b['img1'][None].to(torch_device), b['img2'][None].to(torch_device))
    p1, p2_gt, valid = gt_patch_matches(b['depth1'][None].to(torch_device), b['T21'][None].to(torch_device), b['K_orig'][None].to(torch_device), b['depth2'][None].to(torch_device))
    p2, conf = out['p2'][0].float(), out['conf'][0].float()
    err = (p2 - p2_gt[0]).norm(dim=-1)
    top = conf.argsort(descending=True)[:150].cpu()
    colors = np.where(~valid[0].cpu()[top].numpy(), 'lightgray', np.where((err.cpu()[top] < 4).numpy(), 'lime', 'red'))
    T = b['T21'].numpy()
    show_matches(b['img1'].permute(1, 2, 0).numpy(), b['img2'].permute(1, 2, 0).numpy(), p1.cpu()[top].numpy(), p2.cpu()[top].numpy(),
                 color=colors, title=f'TUM {seq_name}, frames {ds.items[k][1]} -> {ds.items[k][2]}: camera moved '
                                     f'{100 * np.linalg.norm(T[:3, 3]):.1f} cm, rotated {rot_angle_np(T[:3, :3]):.1f}°', name=f'tum_matches_{seq_name}')

# per-step errors along each TUM sequence
fig, axs = plt.subplots(2, len(tum_seqs), figsize=(6 * len(tum_seqs), 6), sharex='col')
for col, seq_name in enumerate(tum_seqs):
    for m in ('frozen DINO argmax', 'matcher_v3_refine'):
        if (seq_name, m) not in tum_results:
            continue
        r = tum_results[(seq_name, m)]
        t_sec = (np.array(r['frames'][1:]) / 30.0)
        axs[0, col].plot(t_sec, r['rot_steps'], label=m)
        axs[1, col].plot(t_sec, r['dir_steps'], label=m)
    axs[0, col].set_title(f'{seq_name}: rotation error per step (deg)')
    axs[1, col].set_title('translation-direction error per step (deg)')
    axs[1, col].set_xlabel('time (s)')
    for a in axs[:, col]:
        a.grid(alpha=0.3)
axs[0, 0].legend(fontsize=8)
plt.tight_layout()
save_fig('tum_errors_per_step')

# loop closure and SLAM on TUM
slam_results = {}
slam_table = {}
pred_v3 = predictors[scale_base]
for seq_name, seq in tum_seqs.items():
    r = tum_results[(seq_name, scale_base)]
    loops, n_cand = find_loops(seq, r['frames'], pred_v3, scale_head)
    gt_pos = r['gt_T'][:, :3, 3]
    T_head, kept_h = slam(r, loops, r['pred_len'], r['est_head'], 'head')
    T_orc, kept_o = slam(r, loops, r['true_len'], r['est_oracle'], 'oracle')
    a_h0, al_h0 = ate(r['est_head'][:, :3, 3], gt_pos)
    a_h1, al_h = ate(T_head[:, :3, 3], gt_pos)
    a_o0, al_o0 = ate(r['est_oracle'][:, :3, 3], gt_pos)
    a_o1, al_o = ate(T_orc[:, :3, 3], gt_pos)
    slam_results[seq_name] = dict(loops=loops, kept=kept_h, aligned_head=al_h, aligned_oracle=al_o)
    slam_table[seq_name] = {'loops kept': len(kept_h), 'VO cm': 100 * a_h0, 'SLAM cm': 100 * a_h1,
                            'VO oracle cm': 100 * a_o0, 'SLAM oracle cm': 100 * a_o1}

print(pd.DataFrame(slam_table).T.round(1))

# trajectories against ground truth, odometry with the kept loops on top and loop closure below
n_seq = len(tum_seqs)
fig, axs = plt.subplots(2, n_seq, figsize=(5 * n_seq, 9), sharex='col', sharey='col', squeeze=False)
for col, seq_name in enumerate(tum_seqs):
    r, sr = tum_results[(seq_name, scale_base)], slam_results[seq_name]
    gt = r['gt']
    a, b2 = np.argsort(gt.std(0))[::-1][:2]
    for row, (traj, color, name) in enumerate([(r['aligned_head'], 'C0', 'odometry (scale head)'),
                                               (sr['aligned_head'], 'C1', 'with loop closure')]):
        ax = axs[row, col]
        ax.plot(gt[:, a], gt[:, b2], 'k-', lw=2, label='ground truth')
        ax.plot(traj[:, a], traj[:, b2], c=color, label=name)
        ax.set_title(f'{seq_name}: {name}')
        ax.set_aspect('equal')
        ax.grid(alpha=0.3)
    for n, l in enumerate(sr['kept']):
        j, i = l[0], l[1]
        axs[0, col].plot([r['aligned_head'][j, a], r['aligned_head'][i, a]],
                         [r['aligned_head'][j, b2], r['aligned_head'][i, b2]], c='hotpink', lw=1.2, ls='--', alpha=0.9,
                         label='loop, same place seen twice' if n == 0 else None)
    axs[0, col].set_title(f'{seq_name}: odometry, {len(sr["kept"])} loops kept')
axs[0, 0].legend(fontsize=8)
axs[1, 0].legend(fontsize=8)
plt.tight_layout()
save_fig('tum_slam')

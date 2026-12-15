
import random
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from vo.config import torch_device, tum_gap, train_gaps
from vo.geometry import centers, rotation_error_deg, direction_error_deg
from vo.data import PairDataset, gt_patch_matches
from vo.solver import solve_pose, essential_loss, essential_from_pose, pose_methods
from vo.odometry import tum_pose

gap_bins = [(2,4), (5,7), (8,10)]

def validation_set(ta_val_trajs):
    val_eval_ds = PairDataset(ta_val_trajs, gaps=train_gaps, stride=25, with_depth=True)
    val_idx = list(range(0, len(val_eval_ds), max(1, len(val_eval_ds)//192)))
    random.Random(0).shuffle(val_idx)
    val_eval_loader = DataLoader(Subset(val_eval_ds, val_idx), batch_size=8, num_workers=2)
    return val_eval_ds, val_eval_loader

# tartanair validation pose erors and match accuracy
@torch.no_grad()
def evaluate(predict, loader, max_pairs=None):
    recs = []
    for b in loader:
        img1, img2 = b['img1'].to(torch_device), b['img2'].to(torch_device)
        K, T21 = b['K'].to(torch_device), b['T21'].to(torch_device)
        with torch.autocast(torch_device.type, dtype=torch.float16, enabled=torch_device.type == 'cuda'):
            out = predict(img1, img2)
        p2, conf = out['p2'].float(), out['conf'].float()
        B = len(p2)
        sol = solve_pose(centers.expand(B, -1, -1), p2, conf, K)
        R_gt, t_gt = T21[:, :3, :3], F.normalize(T21[:, :3, 3], dim=-1)
        rot, dirr = rotation_error_deg(sol['R'], R_gt), direction_error_deg(sol['t'], t_gt)
        el = essential_loss(sol['E'], essential_from_pose(R_gt, t_gt))
        p1, p2_gt, valid = gt_patch_matches(b['depth1'].to(torch_device), T21, b['K_orig'].to(torch_device), b['depth2'].to(torch_device))
        err = (p2-p2_gt).norm(dim=-1)
        for k in range(B):
            v = valid[k]
            e,c = err[k][v], conf[k][v]
            top = c.argsort(descending=True)[:200]
            recs.append(dict(gap=int(b['gap'][k]), rot=rot[k].item(), dir=dirr[k].item(), eloss=el[k].item(),
                             acc2=(e < 2).float().mean().item(), acc4=(e < 4).float().mean().item(),
                             top_acc4=(e[top] < 4).float().mean().item()))
        if max_pairs and len(recs) >= max_pairs:
            break
    def med(key, lo=0, hi=99):
        v = [r[key] for r in recs if lo <= r['gap'] <= hi]
        return float(np.median(v)) if v else float('nan')
    s = {'rot': med('rot'), 'dir': med('dir'), 'eloss': float(np.mean([r['eloss'] for r in recs])),
         'acc2': float(np.mean([r['acc2'] for r in recs])), 'acc4': float(np.mean([r['acc4'] for r in recs])),
         'top_acc4': float(np.mean([r['top_acc4'] for r in recs]))}
    for lo, hi in gap_bins:
        s[f'rot {lo}-{hi}'], s[f'dir {lo}-{hi}'] = med('rot', lo, hi), med('dir', lo, hi)
    return s

def print_table(results):
    rows = {name: {'rot': s['rot'], 'dir': s['dir'], '<4px': s['acc4'], 'top200 <4px': s['top_acc4']} for name, s in results.items()}
    print(pd.DataFrame(rows).T.round(2))

# pose from the same matches with different methods
@torch.no_grad()
def compare_pose_methods(predict, loader, methods=pose_methods):
    recs = {m: [] for m in methods}
    for b in loader:
        img1, img2, K, T21 = b['img1'].to(torch_device), b['img2'].to(torch_device), b['K'].to(torch_device), b['T21'].to(torch_device)
        with torch.autocast(torch_device.type, dtype=torch.float16, enabled=torch_device.type == 'cuda'):
            out = predict(img1, img2)
        p2, conf = out['p2'].float(), out['conf'].float()
        p1 = centers.expand(len(p2), -1, -1)
        R_gt, t_gt = T21[:, :3, :3], F.normalize(T21[:, :3, 3], dim=-1)
        for name, fn in methods.items():
            sol = fn(p1, p2, conf, K)
            rot, dirr = rotation_error_deg(sol['R'], R_gt), direction_error_deg(sol['t'], t_gt)
            recs[name] += [(int(gp), r.item(), d.item()) for gp, r, d in zip(b['gap'], rot, dirr)]
    table = {name: {'rot': np.median([r for gp, r, d in rr]), 'dir': np.median([d for gp, r, d in rr])} for name, rr in recs.items()}
    print(pd.DataFrame(table).T.round(2))
    return recs


# match accuracy on TUM against the kinect depth
@torch.no_grad()
def tum_match_diagnosis(predict, seq, gap=tum_gap, max_pairs=120):
    ds = PairDataset([seq], gaps=(gap,), stride=3, with_depth=True)
    idx = list(range(0, len(ds), max(1, len(ds) // max_pairs)))
    recs=[]
    for b in DataLoader(Subset(ds, idx), batch_size=8, num_workers=2):
        img1, img2, K, T21 = b['img1'].to(torch_device), b['img2'].to(torch_device), b['K'].to(torch_device), b['T21'].to(torch_device)
        with torch.autocast(torch_device.type, dtype=torch.float16, enabled=torch_device.type == 'cuda'):
            out = predict(img1, img2)
        p2, conf = out['p2'].float(), out['conf'].float()
        p1, p2_gt, valid = gt_patch_matches(b['depth1'].to(torch_device), T21, b['K_orig'].to(torch_device), b['depth2'].to(torch_device))
        P1 = p1.expand(len(p2), -1, -1)
        R_gt, t_gt = T21[:, :3, :3], F.normalize(T21[:, :3, 3], dim=-1)
        sol_net = tum_pose(P1, p2, conf, K)
        err = (p2-p2_gt).norm(dim=-1)
        for k in range(len(p2)):
            v = valid[k]
            if v.sum()<50: # too little kinect depth in this frame
                continue
            e, c = err[k][v], conf[k][v]
            top = c.argsort(descending=True)[:200]
            recs.append(dict(valid=v.float().mean().item(), acc2=(e < 2).float().mean().item(), acc4=(e < 4).float().mean().item(),
                             top_acc4=(e[top] < 4).float().mean().item(),
                             dir_net=direction_error_deg(sol_net['t'][k], t_gt[k]).item(),
                             rot_net=rotation_error_deg(sol_net['R'][k], R_gt[k]).item()))
    return {k: (np.median if k.startswith(('dir', 'rot')) else np.mean)([r[k] for r in recs]) for k in recs[0]}, len(recs)

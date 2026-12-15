import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ['MPLBACKEND'] = 'Agg'

import time

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler, Subset

from vo.config import torch_device, ckpt_dir
from vo.data import load_tartanair, PairDataset
from vo.model import build_model
from vo.scale_head import ScaleHead, scale_base, scale_gaps, scale_steps, scale_batch_size, scale_lr, scale_ckpt, scale_batch

ta_train_trajs, ta_val_trajs, ta_val = load_tartanair()

base_ck = torch.load(ckpt_dir / f'{scale_base}.pt', map_location=torch_device, weights_only=False)
base_model = build_model(base_ck, refine=True).eval()
for p in base_model.parameters():
    p.requires_grad_(False)
scale_head = ScaleHead().to(torch_device)

if scale_ckpt.exists():
    scale_head.load_state_dict(torch.load(scale_ckpt, map_location=torch_device, weights_only=False)['scale_head'])
else:
    scale_ds = PairDataset(ta_train_trajs, gaps=scale_gaps)
    scale_loader = DataLoader(scale_ds, batch_size=scale_batch_size, num_workers=2, drop_last=True, pin_memory=True,
                              sampler=RandomSampler(scale_ds, replacement=True, num_samples=scale_steps * scale_batch_size))
    opt_s = torch.optim.AdamW(scale_head.parameters(), lr=scale_lr, weight_decay=1e-4)
    sched_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, scale_steps)
    t0, run = time.time(), []
    for it, b in enumerate(scale_loader, 1):
        f1, f2, feats, target = scale_batch(base_model, b)
        loss = (scale_head(f1, f2, feats) - target).abs().mean()
        opt_s.zero_grad()
        loss.backward()
        opt_s.step()
        sched_s.step()
        run.append(loss.item())
        if it % 100 == 0:
            print(f'step {it:5d} | |log error| {np.mean(run):.3f} (x{np.exp(np.mean(run)):.2f}) | {(time.time() - t0) / it:.2f}s/step')
            run = []
    torch.save({'scale_head': scale_head.state_dict(), 'base': scale_base}, scale_ckpt)
scale_head.eval()

# validation of the predicted step length
errs, gaps_v = [], []
with torch.no_grad():
    for b in DataLoader(Subset(PairDataset(ta_val_trajs, gaps=scale_gaps, stride=15), list(range(0, 600, 3))), batch_size=16, num_workers=2):
        f1, f2, feats, target = scale_batch(base_model, b)
        errs += (scale_head(f1, f2, feats) - target).abs().tolist()
        gaps_v += b['gap'].tolist()
errs = np.array(errs)
print(f'scale head typical error factor x{np.exp(np.median(errs)):.2f}')

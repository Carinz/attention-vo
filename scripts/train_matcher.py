

import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ['MPLBACKEND'] = 'Agg'

import argparse
import math
import time

import numpy as np
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, RandomSampler

from vo.config import torch_device, ckpt_dir, train_gaps, grid_h, grid_w, img_h, img_w
from vo.data import load_tartanair, PairDataset, gt_patch_matches
from vo.model import build_model, predict_dino_baseline
from vo.train import train_step
from vo.evaluation import validation_set, evaluate, print_table
from vo.plots import save_fig, show_matches

# the 3 trained models
presets = {
    'matcher_v1': dict(supervision='pose', use_refine=False, init_from=None),
    'matcher_v2_depth': dict(supervision='depth', use_refine=False, init_from=None),
    'matcher_v3_refine': dict(supervision='depth', use_refine=True, init_from='matcher_v2_depth'),
}
parser = argparse.ArgumentParser()
parser.add_argument('--run', default='matcher_v3_refine', choices=list(presets))
args = parser.parse_args()
run_name = args.run
supervision = presets[run_name]['supervision']
use_refine = presets[run_name]['use_refine']
init_from = presets[run_name]['init_from']

ta_train_trajs, ta_val_trajs, ta_val = load_tartanair()
val_eval_ds, val_eval_loader = validation_set(ta_val_trajs)

baseline_eval = evaluate(predict_dino_baseline, val_eval_loader)
print_table({'frozen DINO argmax': baseline_eval})

# training configuration
loss_w = {'coarse': 1.0, 'fine': 0.5, 'refine': 1.0, 'conf': 0.5, 'pose': 0.5}
batch_size = 8
lr = 3e-4
weight_decay = 1e-4
total_steps = 6000
warmup_steps = 300
eval_every = 500
ckpt_every = 250
time_limit_min = 150 # stop and save before the Colab session runs out re-run to continue

ckpt_path = ckpt_dir / f'{run_name}.pt'
do_training = not (ckpt_path.exists() and torch.load(ckpt_path, map_location='cpu', weights_only=False)['step'] >= total_steps)
step, history = 0, {'train': [], 'val': []}
model = build_model(refine=use_refine)

if do_training:
    train_ds = PairDataset(ta_train_trajs, gaps=train_gaps, with_depth=(supervision == 'depth'))
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=RandomSampler(train_ds, replacement=True, num_samples=10**8),
                              num_workers=2, pin_memory=True, drop_last=True, persistent_workers=True)
    matcher_lr = lr * (0.3 if init_from else 1.0)
    param_groups = [{'params': list(model.matcher.parameters()), 'lr': matcher_lr}]
    if use_refine:
        param_groups.append({'params': list(model.fine.parameters()), 'lr': lr})
    opt = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup_steps) * 0.5 * (1 + math.cos(math.pi * min(s, total_steps) / total_steps)))
    scaler = torch.amp.GradScaler('cuda', enabled=torch_device.type == 'cuda')

    def save_checkpoint():
        torch.save({'step': step, 'matcher': model.matcher.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(),
                    'fine': model.fine.state_dict() if model.fine is not None else None,
                    'scaler': scaler.state_dict(), 'history': history}, ckpt_path)

if ckpt_path.exists():
    ck = torch.load(ckpt_path, map_location=torch_device, weights_only=False)
    model.matcher.load_state_dict(ck['matcher'])
    if model.fine is not None and ck.get('fine'):
        model.fine.load_state_dict(ck['fine'])
    step, history = ck['step'], ck['history']
    if do_training:
        opt.load_state_dict(ck['opt'])
        sched.load_state_dict(ck['sched'])
        scaler.load_state_dict(ck['scaler'])
elif init_from:
    init = torch.load(ckpt_dir / f'{init_from}.pt', map_location=torch_device, weights_only=False)
    model.matcher.load_state_dict(init['matcher'])

# training loop
if do_training:
    model.train()
    train_iter = iter(train_loader)
t_start, t_log, n_skipped = time.time(), time.time(), 0
running = []
while do_training and step < total_steps:
    loss, stats = train_step(model, next(train_iter), loss_w)
    if not torch.isfinite(loss):
        n_skipped += 1
        opt.zero_grad(set_to_none=True)
        continue
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']], 1.0)
    scaler.step(opt)
    scaler.update()
    sched.step()
    step += 1
    running.append(stats)

    if step % 50 == 0:
        avg = {k: float(np.mean([r[k] for r in running])) for k in running[0]}
        history['train'].append((step, avg))
        running = []
        parts = ' '.join(f'{k[2:]} {v:.3f}' for k, v in avg.items() if k.startswith('L_'))
        acc = f' | acc<2px {avg["acc2"]:.2f} <4px {avg["acc4"]:.2f}' if 'acc4' in avg else ''
        print(f'step {step:5d} | loss {avg["loss"]:.3f} ({parts}) | rot {avg["rot"]:5.2f}° | dir {avg["dir"]:5.1f}°{acc} | '
              f'conf {avg["conf"]:.3f} | {(time.time() - t_log) / 50:.2f}s/step | skipped {n_skipped}')
        t_log = time.time()
    if step % ckpt_every == 0:
        save_checkpoint()
    if step % eval_every == 0:
        model.eval()
        v = evaluate(lambda img_a, img_b: model(img_a, img_b), val_eval_loader, max_pairs=96)
        history['val'].append((step, v))
        print_table({f'val @ {step}': v})
        model.train()
        t_log = time.time()
    if (time.time() - t_start) / 60 > time_limit_min:
        print('time limit reached, saving')
        break
if do_training:
    save_checkpoint()

# results learning curves and full validation
tr_steps = [st for st, h in history['train']]
va_steps = [st for st, h in history['val']]
fig, axs = plt.subplots(1, 3, figsize=(16, 3.8))
axs[0].plot(tr_steps, [h['L_pose'] for st, h in history['train']], label='train')
axs[0].plot(va_steps, [h['eloss'] for st, h in history['val']], 'o-', label='val')
axs[0].set_title('essential (pose) loss')
axs[0].legend()
axs[1].plot(tr_steps, [h['dir'] for st, h in history['train']], label='train dir')
axs[1].plot(va_steps, [h['dir'] for st, h in history['val']], 'o-', label='val dir')
axs[1].plot(tr_steps, [h['rot'] for st, h in history['train']], label='train rot')
axs[1].plot(va_steps, [h['rot'] for st, h in history['val']], 'o-', label='val rot')
axs[1].axhline(baseline_eval['dir'], ls='--', c='gray', label='DINO baseline dir')
axs[1].set_title('median error (deg)')
axs[1].legend(fontsize=8)
if 'acc4' in history['train'][0][1]:
    axs[2].plot(tr_steps, [h['acc4'] for st, h in history['train']], label='train, all matches <4px')
axs[2].plot(va_steps, [h['acc4'] for st, h in history['val']], 'o-', label='val, all matches <4px')
axs[2].plot(va_steps, [h['top_acc4'] for st, h in history['val']], 'o-', label='200 most confident <4px')
axs[2].axhline(baseline_eval['acc4'], ls='--', c='gray', label='DINO baseline <4px')
axs[2].set_title('match accuracy (val)')
axs[2].legend(fontsize=8)
for a in axs:
    a.set_xlabel('step')
    a.grid(alpha=0.3)
plt.tight_layout()
save_fig(f'learning_curves_{run_name}')

model.eval()
final_eval = evaluate(lambda img_a, img_b: model(img_a, img_b), val_eval_loader)
print_table({'frozen DINO argmax': baseline_eval, f'{run_name} (step {step})': final_eval})

# what the matcher learned on one validation pair
model.eval()
b = val_eval_ds[len(val_eval_ds) // 2]
with torch.no_grad(), torch.autocast(torch_device.type, dtype=torch.float16, enabled=torch_device.type == 'cuda'):
    out = model(b['img1'][None].to(torch_device), b['img2'][None].to(torch_device), return_attn=True)
p1, p2_gt, valid = gt_patch_matches(b['depth1'][None].to(torch_device), b['T21'][None].to(torch_device), b['K_orig'][None].to(torch_device), b['depth2'][None].to(torch_device))
p2, conf = out['p2'][0].float(), out['conf'][0].float()
err = (p2 - p2_gt[0]).norm(dim=-1)
img1_np, img2_np = b['img1'].permute(1, 2, 0).numpy(), b['img2'].permute(1, 2, 0).numpy()

# the 150 most confident matches green = within 4 px red = wrong
top = conf.argsort(descending=True)[:150]
top = top[valid[0][top]].cpu()
show_matches(img1_np, img2_np, p1.cpu()[top].numpy(), p2.cpu()[top].numpy(),
             color=np.where((err.cpu()[top] < 4).numpy(), 'lime', 'red'), max_lines=150,
             title=f'learned matches, 150 most confident (gap {b["gap"]})', name=f'learned_matches_{run_name}')

# confidence map
fig, axs = plt.subplots(1, 3, figsize=(16, 4))
axs[0].imshow(img1_np)
axs[0].imshow(conf.reshape(grid_h, grid_w).cpu(), cmap='magma', alpha=0.6,
                                      extent=(0, img_w, img_h, 0))
axs[0].set_title('frame 1: patch confidence (cyan x = example patch)', fontsize=11)
# one patch its row of P and its last cross attention over frame 2
i = int(top[0])
axs[0].scatter(*p1[i].cpu().numpy(), c='cyan', s=60, marker='x')
axs[1].imshow(img2_np)
axs[1].imshow(out['cross_attn'][-1][0, i].reshape(grid_h, grid_w).cpu(), cmap='viridis', alpha=0.6, extent=(0, img_w, img_h, 0))
axs[1].scatter(*p2_gt[0, i].cpu().numpy(), c='red', s=60, marker='+')
axs[1].set_title('frame 2: last cross-attention of the example patch', fontsize=11)
axs[2].imshow(img2_np)
axs[2].imshow(out['P'][0, i].float().reshape(grid_h, grid_w).cpu(), cmap='viridis', alpha=0.6, extent=(0, img_w, img_h, 0))
axs[2].scatter(*p2_gt[0, i].cpu().numpy(), c='red', s=60, marker='+')
axs[2].set_title('frame 2: P for the example patch (+ = true match)', fontsize=11)
for a in axs:
    a.axis('off')
plt.tight_layout()
save_fig(f'confidence_and_attention_{run_name}')


import torch
import torch.nn.functional as F
from vo.config import torch_device, patch, grid_h, grid_w
from vo.geometry import centers, invert_rigid, rotation_error_deg, direction_error_deg
from vo.data import gt_patch_matches
from vo.model import refine_radius, refine_step
from vo.solver import solve_pose, essential_loss, essential_from_pose

def photometric_augment(img):
    B = img.shape[0]
    c = 1 + (torch.rand(B, 1, 1, 1, device=img.device) - 0.5) * 0.4
    b = (torch.rand(B, 1, 1, 1, device=img.device) - 0.5) * 0.2
    return ((img - 0.5) * c + 0.5 + b).clamp(0, 1)

def gt_patch_index(p2):
    # index of the patch that contains pixel p2
    col = ((p2[..., 0]+0.5) / patch).floor().long().clamp(0, grid_w-1)
    row = ((p2[..., 1]+0.5) / patch).floor().long().clamp(0, grid_h-1)
    return row * grid_w + col

def train_step(model, b, loss_w):
    img1, img2 = b['img1'].to(torch_device, non_blocking=True), b['img2'].to(torch_device, non_blocking=True)
    K, K_orig, T21 = b['K'].to(torch_device), b['K_orig'].to(torch_device), b['T21'].to(torch_device)
    has_depth = 'depth1' in b
    swap = torch.rand(len(img1), device=torch_device) < 0.5
    sw4 = swap[:, None, None, None]
    img1, img2 = torch.where(sw4, img2, img1), torch.where(sw4, img1, img2)
    T21 = torch.where(swap[:, None, None], invert_rigid(T21), T21)
    if has_depth:
        d1, d2 = b['depth1'].to(torch_device), b['depth2'].to(torch_device)
        d1, d2 = torch.where(swap[:, None, None], d2, d1), torch.where(swap[:, None, None], d1, d2)
    img1, img2 = photometric_augment(img1), photometric_augment(img2)
    R_gt, t_gt = T21[:, :3, :3], F.normalize(T21[:, :3, 3], dim=-1)
    moving = T21[:, :3, 3].norm(dim=-1) > 0.01
    B = len(img1)

    with torch.autocast(torch_device.type, dtype=torch.float16, enabled=torch_device.type == 'cuda'):
        out = model(img1, img2)

    # pose loss through the solver
    sol = solve_pose(centers.expand(B, -1, -1), out['p2'], out['conf'], K)
    per_pair = essential_loss(sol['E'], essential_from_pose(R_gt, t_gt))
    losses = {'pose': (per_pair * moving).sum() / moving.sum().clamp(min=1)}
    stats = {}

    if has_depth:
        with torch.no_grad():
            p1, p2_gt, valid = gt_patch_matches(d1, T21, K_orig, d2)
            j_gt = gt_patch_index(p2_gt)
        P = out['P']
        n_valid = valid.sum().clamp(min=1)
        # coarse loss probability of the correct patch
        P_true = P.gather(2, j_gt[..., None]).squeeze(-1)
        losses['coarse'] = (-(P_true + 1e-6).log() * valid).sum() / n_valid
        # fine loss pixel error of the sub-patch match
        p2c = out.get('p2_coarse', out['p2'])
        err_c = (p2c - p2_gt).norm(dim=-1)
        best = P.argmax(2)
        near = ((best // grid_w-j_gt // grid_w).abs() <= 1) & ((best % grid_w - j_gt % grid_w).abs() <= 1)
        fine_mask = valid & near
        losses['fine'] = (F.smooth_l1_loss(err_c / patch, torch.zeros_like(err_c), beta=0.1, reduction='none')
                          * fine_mask).sum() / fine_mask.sum().clamp(min=1)
        err = (out['p2'] - p2_gt).norm(dim=-1)
        # refine loss pixel error of the refined match
        if 'p2_coarse' in out:
            ref_mask = valid & ((p2c.detach() - p2_gt).abs().amax(-1) < refine_radius)
            losses['refine'] = (F.smooth_l1_loss(err / refine_step, torch.zeros_like(err), beta=0.1, reduction='none')
                                * ref_mask).sum() / ref_mask.sum().clamp(min=1)
        # confidence loss high for patches visible in the other frame
        losses['conf'] = F.binary_cross_entropy(out['conf'].clamp(1e-6, 1 - 1e-6), valid.float())
        stats['acc4'] = ((err < 4) & valid).sum().item() / n_valid.item()
        stats['acc2'] = ((err < 2) & valid).sum().item() / n_valid.item()

    loss = sum(loss_w[k] * v for k, v in losses.items())
    stats.update({'loss': loss.item(), **{f'L_{k}': v.item() for k, v in losses.items()},
                  'rot': rotation_error_deg(sol['R'], R_gt).median().item(),
                  'dir': direction_error_deg(sol['t'], t_gt).median().item(),
                  'conf': out['conf'].mean().item(),
                  'temp': model.matcher.log_temp.exp().item()})
    return loss, stats

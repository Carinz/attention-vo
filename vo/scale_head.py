import torch
import torch.nn as nn
from vo.config import torch_device, ckpt_dir
from vo.geometry import centers
from vo.solver import to_normalized_coords, ransac_pose


def rotate_points(p1, R, K):
    # where pixels p1 would move if the camera only rotated
    y = to_normalized_coords(p1, K) @ R.transpose(1, 2) @ K.transpose(1, 2)
    return y[..., :2] / y[..., 2:].clamp(min=1e-6)

@torch.no_grad()
def geometry_features(out, K, n_top=200):
    p2, conf = out['p2'].float(), out['conf'].float()
    p1 = centers.expand(len(p2), -1, -1)
    sol = ransac_pose(p1, p2, conf, K, thresh_px=2.0)
    inl = sol['inliers']
    top = conf >= conf.topk(n_top, dim=1).values[:, -1:]
    flow = (p2 - p1).norm(dim=-1)
    parallax = (p2 - rotate_points(p1, sol['R'], K)).norm(dim=-1)
    def masked_median(v, m):
        return v.masked_fill(~m, float('nan')).nanmedian(dim=1).values.nan_to_num(0.0)
    angle = torch.rad2deg(torch.acos(((sol['R'].diagonal(dim1=1, dim2=2).sum(-1) - 1) / 2).clamp(-1, 1)))
    feats = torch.stack([masked_median(flow, top), masked_median(parallax, inl), angle, inl.float().mean(1) * 10], -1)
    return feats, sol

class ScaleHead(nn.Module):
    def __init__(self, dim=256, n_geo=4):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(2 * dim + n_geo, 256), nn.GELU(), nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 1))

    def forward(self, f1, f2, geo):
        x = torch.cat([f1.mean(1), f2.mean(1), torch.log1p(geo.clamp(min=0))], -1)
        return self.mlp(x).squeeze(-1) # predicted log distance in meters

scale_base = 'matcher_v3_refine'
scale_run = 'scale_head_v1'
scale_gaps = tuple(range(1, 11))
scale_steps, scale_batch_size, scale_lr = 3000, 16, 1e-3
scale_ckpt = ckpt_dir / f'{scale_run}.pt'

def scale_batch(base_model, b):
    img1, img2, K, T21 = b['img1'].to(torch_device), b['img2'].to(torch_device), b['K'].to(torch_device), b['T21'].to(torch_device)
    with torch.no_grad(), torch.autocast(torch_device.type, dtype=torch.float16, enabled=torch_device.type == 'cuda'):
        out = base_model(img1, img2)
    feats, ransac_sol = geometry_features(out, K)
    target = T21[:, :3, 3].norm(dim=-1).clamp(min=1e-3).log()
    return out['f1'].float(), out['f2'].float(), feats, target

def load_scale_head():
    scale_head = ScaleHead().to(torch_device)
    scale_head.load_state_dict(torch.load(scale_ckpt, map_location=torch_device, weights_only=False)['scale_head'])
    return scale_head.eval()

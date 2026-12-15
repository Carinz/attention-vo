
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


from vo.config import torch_device, ckpt_dir, img_h, img_w, grid_h, grid_w
from vo.geometry import patch_centers, centers

# frozen DINOv2
dino = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14').to(torch_device).eval()
for p in dino.parameters():
    p.requires_grad_(False)
imagenet_mean = torch.tensor([0.485, 0.456, 0.406], device=torch_device).view(1, 3, 1, 1)
imagenet_std = torch.tensor([0.229, 0.224, 0.225], device=torch_device).view(1, 3, 1, 1)
dino_dim = dino.embed_dim

def dino_tokens(img, layers=(11,)):
    # patch tokens of DINOv2 at several layers
    x = (img.to(torch_device) - imagenet_mean) / imagenet_std
    outs = dino.get_intermediate_layers(x, n=list(layers), reshape=False, norm=True)
    return dict(zip(layers, outs))

def nn_matches(f1, f2):
    # nearest neighbor in frame 2 for each patch of frame 1 and whether the match is mutual
    f1, f2 = F.normalize(f1, dim=-1), F.normalize(f2, dim=-1)
    S = f1 @ f2.transpose(1, 2)
    nn12 = S.argmax(2)
    nn21 = S.argmax(1)
    mutual = nn21.gather(1, nn12) == torch.arange(f1.shape[1], device=f1.device)[None]
    return nn12, mutual, S

dino_layer = 4 # chosen from the layer comparison below (layer 4 was best)


# the matcher
def windowed_soft_argmax(prob, win=1):
    # best patch then a weighted average of the patch centers in a 3x3 window around it
    B, N, M = prob.shape
    best = prob.argmax(2)
    br,bc = best // grid_w, best%grid_w
    rows = torch.arange(grid_h, device=prob.device)
    cols = torch.arange(grid_w, device=prob.device)
    mask = (((rows[None, None, :] - br[..., None]).abs() <= win)[..., :, None] &
            ((cols[None, None, :] - bc[..., None]).abs() <= win)[..., None, :]).reshape(B, N, M)
    w = prob*mask
    w = w / w.sum(2, keepdim=True).clamp_min(1e-12)
    return w @ patch_centers(prob.device)

def dino_features(img, layer=dino_layer):
    # patch tokens after block layer
    x = (img - imagenet_mean) / imagenet_std
    x = dino.prepare_tokens_with_masks(x)
    for blk in dino.blocks[:layer + 1]:
        x = blk(x)
    x = dino.norm(x)
    return x[:, 1 + dino.num_register_tokens:]

def sincos_2d(dim, h, w):
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
    omega = 1.0 / (10000 ** (torch.arange(dim // 4) / (dim // 4)))
    parts = []
    for coord in (x.flatten().float(), y.flatten().float()):
        a = coord[:, None] * omega[None]
        parts += [a.sin(), a.cos()]
    return torch.cat(parts, 1)


class AttnLayer(nn.Module):
    # one transformer block that does self or cross attention
    def __init__(self, dim, heads, mlp_ratio=2):
        super().__init__()
        self.norm_q, self.norm_kv, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp_ratio), nn.GELU(), nn.Linear(dim * mlp_ratio, dim))

    def forward(self, x, source, need_weights=False):
        kv = self.norm_kv(source)
        out, w = self.attn(self.norm_q(x), kv, kv, need_weights=need_weights, average_attn_weights=True)
        x = x + out
        x = x + self.mlp(self.norm2(x))
        return x, w


class Matcher(nn.Module):
    def __init__(self, in_dim=dino_dim, dim=256, heads=4, kinds=('cross', 'self', 'cross', 'self'), temp=0.1):
        super().__init__()
        self.kinds = kinds
        self.proj = nn.Linear(in_dim, dim)
        self.register_buffer('pe', sincos_2d(dim, grid_h, grid_w), persistent=False)
        self.layers = nn.ModuleList([AttnLayer(dim, heads) for kind in kinds])
        self.out_norm = nn.LayerNorm(dim)
        self.log_temp = nn.Parameter(torch.tensor(math.log(temp)))

    def forward(self, f1, f2, return_attn=False):
        x1, x2 = self.proj(f1) + self.pe, self.proj(f2) + self.pe
        cross_attn = []
        for layer, kind in zip(self.layers, self.kinds):
            s1, s2 = (x1, x2) if kind == 'self' else (x2, x1)
            n1, a1 = layer(x1, s1, need_weights=return_attn and kind == 'cross')
            n2, a2 = layer(x2, s2)
            x1, x2 = n1, n2
            if a1 is not None:
                cross_attn.append(a1.float())
        x1 = F.normalize(self.out_norm(x1).float(), dim=-1)
        x2 = F.normalize(self.out_norm(x2).float(), dim=-1)
        temp = self.log_temp.exp().clamp(0.01, 1.0)
        S = x1 @ x2.transpose(1, 2) / temp
        P = S.softmax(2) * S.softmax(1) # dual softmax
        return {'S': S, 'P': P, 'f1': x1, 'f2': x2, 'cross_attn': cross_attn}


refine_radius = 10
refine_step = 2

class FineCNN(nn.Module):
    # small CNN for pixel accurate matches at 1/2 resolution
    def __init__(self, dim=64):
        super().__init__()
        def block(cin, cout, stride):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))
        self.net = nn.Sequential(block(3, 32, 1), block(32, 32, 1), block(32, 64, 2), block(64, 64, 1), block(64, 64, 1),
                                 nn.Conv2d(64, dim, 1))
        self.log_temp = nn.Parameter(torch.tensor(math.log(0.1)))

    def forward(self, img):
        return self.net((img - imagenet_mean) / imagenet_std)

def sample_feats(fmap, pts):
    # bilinear sampling of a feature map at pixel positions
    grid = torch.stack([(pts[..., 0] + 0.5) / img_w * 2 - 1, (pts[..., 1] + 0.5) / img_h * 2 - 1], -1)[:, :, None]
    return F.grid_sample(fmap, grid, mode='bilinear', align_corners=False)[..., 0].transpose(1, 2)

def refine_matches(fine, fmap1, fmap2, p1, p2c):
    # searches a small window around the coarse match and returns the expected offset
    B, N = p2c.shape[:2]
    r = torch.arange(-refine_radius, refine_radius + 1, refine_step, device=p2c.device, dtype=p2c.dtype)
    offs = torch.stack(torch.meshgrid(r, r, indexing='xy'), -1).reshape(-1, 2)
    q = F.normalize(sample_feats(fmap1, p1), dim=-1)
    win = sample_feats(fmap2, (p2c[:, :, None] + offs).reshape(B, -1, 2))
    win = F.normalize(win.reshape(B, N, len(offs), -1), dim=-1)
    score = (win * q[:, :, None]).sum(-1) / fine.log_temp.exp().clamp(0.01, 1.0)
    prob = score.softmax(-1)
    return p2c + prob @ offs


class AttnVO(nn.Module):
    # DINOv2 then the matcher then the optional fine stage
    def __init__(self, matcher, fine=None, win=1):
        super().__init__()
        self.matcher, self.fine, self.win = matcher, fine, win

    def forward(self, img1, img2, return_attn=False):
        with torch.no_grad():
            f1, f2 = dino_features(torch.cat([img1, img2])).chunk(2)
        out = self.matcher(f1, f2, return_attn)
        if self.fine is not None:
            fm1, fm2 = self.fine(torch.cat([img1, img2])).chunk(2)
        with torch.autocast(torch_device.type, enabled=False):
            P = out['P'].float()
            out['conf'] = P.sum(2) # attention mass each patch receives
            out['p2'] = windowed_soft_argmax(P, self.win) # match location in frame 2
            if self.fine is not None:
                out['p2_coarse'] = out['p2']
                p1 = centers.expand(len(P), -1, -1)
                out['p2'] = refine_matches(self.fine, fm1.float(), fm2.float(), p1, out['p2'].detach())
        return out

def build_model(ckpt=None, refine=False):
    m = AttnVO(Matcher(), FineCNN() if refine else None).to(torch_device)
    if ckpt is not None:
        m.matcher.load_state_dict(ckpt['matcher'])
        if refine and 'fine' in ckpt:
            m.fine.load_state_dict(ckpt['fine'])
    return m


# loading trained models
def load_predictor(name):
    ck = torch.load(ckpt_dir / f'{name}.pt', map_location=torch_device, weights_only=False)
    m = build_model(ck, refine=bool(ck.get('fine'))).eval()
    return lambda img_a, img_b: m(img_a, img_b)

def predict_dino_baseline(img1, img2):
    f1, f2 = dino_features(torch.cat([img1, img2])).chunk(2)
    nn12, mutual, S = nn_matches(f1, f2)
    return {'p2': centers[nn12], 'conf': mutual.float()}

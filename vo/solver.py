

import math
import torch
import torch.nn.functional as F
from vo.geometry import skew, rotation_error_deg, direction_error_deg

# weighted eight point solver and pose from E
def to_normalized_coords(pts, K):
    # pixels to rays
    homo = torch.cat([pts, torch.ones_like(pts[..., :1])], -1)
    return torch.einsum('bij,bnj->bni', torch.linalg.inv(K), homo)

def hartley(x, w):
    # weighted centering and isotropic scaling
    c = (w[..., None] * x[..., :2]).sum(1)
    d = (w * (x[..., :2] - c[:, None]).norm(dim=-1)).sum(1)
    s = math.sqrt(2) / (d + 1e-12)
    z, o = torch.zeros_like(s), torch.ones_like(s)
    T = torch.stack([torch.stack([s, z, -s * c[:, 0]], -1),
                     torch.stack([z, s, -s * c[:, 1]], -1),
                     torch.stack([z, z, o], -1)], -2)
    return torch.einsum('bij,bnj->bni', T, x), T

def weighted_eight_point(x1, x2, w, eps=1e-12):
    # weighted eight point algorithm returns E with unit norm
    w = w / (w.sum(1, keepdim=True) + 1e-12)
    x1n, T1 = hartley(x1, w)
    x2n, T2 = hartley(x2, w)
    a, b = x1n, x2n
    A = torch.stack([b[..., 0] * a[..., 0], b[..., 0] * a[..., 1], b[..., 0],
                     b[..., 1] * a[..., 0], b[..., 1] * a[..., 1], b[..., 1],
                     a[..., 0], a[..., 1], torch.ones_like(a[..., 0])], -1)
    M = A.transpose(1, 2) @ (w[..., None] * A)
    M = M + eps * torch.eye(9, dtype=M.dtype, device=M.device)
    evals, evecs = torch.linalg.eigh(M)
    E = evecs[..., 0].reshape(-1, 3, 3)
    E = T2.transpose(1, 2) @ E @ T1
    return E/E.flatten(1).norm(dim=1)[:, None, None]

def project_to_essential(E):
    U, S, Vh = torch.linalg.svd(E)
    S = torch.tensor([1.0, 1.0, 0.0], dtype=E.dtype, device=E.device).expand_as(S)
    return U @ torch.diag_embed(S) @ Vh

def decompose_essential(E):
    # the 4 possible R and t from E
    U, S, Vh = torch.linalg.svd(E)
    U = U * torch.sign(torch.det(U))[:, None, None]
    Vh = Vh * torch.sign(torch.det(Vh))[:, None, None]
    W = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]], dtype=E.dtype, device=E.device)
    R1, R2 = U @ W @ Vh, U @ W.T @ Vh
    t = U[..., 2]
    return torch.stack([R1, R1, R2, R2], 1), torch.stack([t, -t, t, -t], 1)

def cheirality_score(R, t, x1, x2, w):
    # triangulates each match and counts weighted points in front of both cameras
    a = x2
    b = -torch.einsum('bij,bnj->bni', R, x1)
    A11, A12, A22 = (a * a).sum(-1), (a * b).sum(-1), (b * b).sum(-1)
    r1, r2 = (a * t[:, None]).sum(-1), (b * t[:, None]).sum(-1)
    det = A11 * A22 - A12 ** 2 + 1e-12
    d2 = (A22 * r1 - A12 * r2) / det
    d1 = (A11 * r2 - A12 * r1) / det
    return (w * ((d1 > 0) & (d2 > 0)).to(w.dtype)).sum(1)

def recover_pose(E, x1, x2, w, R_gt=None, t_gt=None):
    Rc, tc = decompose_essential(project_to_essential(E))
    if R_gt is None:
        score = torch.stack([cheirality_score(Rc[:, k], tc[:, k], x1, x2, w) for k in range(4)], 1)
        idx = score.argmax(1)
    else:
        err = rotation_error_deg(Rc, R_gt[:, None]) + direction_error_deg(tc, t_gt[:, None])
        idx = err.argmin(1)
    b = torch.arange(E.shape[0], device=E.device)
    return Rc[b, idx], tc[b, idx]

def essential_from_pose(R, t):
    E = skew(F.normalize(t, dim=-1)) @ R
    return E / E.flatten(1).norm(dim=1)[:, None, None]

def essential_loss(E_pred, E_gt):
    d1 = (E_pred - E_gt).flatten(1).norm(dim=1)
    d2 = (E_pred + E_gt).flatten(1).norm(dim=1)
    return torch.minimum(d1, d2)

def solve_pose(p1, p2, w, K, R_gt=None, t_gt=None):
    # pose from weighted matches gradients flow to p2 and w through E
    x1 = to_normalized_coords(p1.double(), K.double())
    x2 = to_normalized_coords(p2.double(), K.double())
    wd = w.double()
    E = weighted_eight_point(x1, x2, wd)
    with torch.no_grad():
        R, t = recover_pose(E, x1, x2, wd,
                            None if R_gt is None else R_gt.double(),
                            None if t_gt is None else t_gt.double())
    return {'E': E.float(), 'R': R.float(), 't': t.float()}


# ransac at test time only
def sampson_sq(E, x1, x2):
    # squared Sampson distance of every match to every E
    Ex1 = x1 @ E.transpose(-1, -2)
    Etx2 = x2 @ E
    num = (x2 * Ex1).sum(-1) ** 2
    den = Ex1[..., 0] ** 2 + Ex1[..., 1] ** 2 + Etx2[..., 0] ** 2 + Etx2[..., 1] ** 2
    return num / den.clamp_min(1e-15)

@torch.no_grad()
def ransac_pose(p1, p2, conf, K, n_hyp=256, thresh_px=1.0, seed=0):
    x1 = to_normalized_coords(p1.double(), K.double())
    x2 = to_normalized_coords(p2.double(), K.double())
    B,N = conf.shape
    w = conf.double().clamp_min(1e-9)
    g = torch.Generator(device=conf.device).manual_seed(seed)
    idx = torch.multinomial(w.repeat_interleave(n_hyp, 0), 8, replacement=False, generator=g)
    pick = lambda x: x.repeat_interleave(n_hyp, 0).gather(1, idx[..., None].expand(-1, -1, 3))
    E_h = weighted_eight_point(pick(x1), pick(x2), torch.ones(idx.shape, dtype=torch.double, device=idx.device))
    E_h = project_to_essential(E_h).view(B, n_hyp, 3, 3)
    d = sampson_sq(E_h, x1[:, None], x2[:, None])
    inl = d < (thresh_px / K[:, 0, 0].double())[:, None, None] ** 2
    best = (inl * w[:, None]).sum(-1).argmax(1)
    inliers = inl[torch.arange(B, device=idx.device), best]
    w_final = w * inliers
    E = weighted_eight_point(x1, x2, w_final)
    R, t = recover_pose(E, x1, x2, w_final)
    return {'E': E.float(), 'R': R.float(), 't': t.float(), 'inliers': inliers}

def topk_weights(conf, k):
    thr = conf.topk(k, dim=1).values[:, -1:]
    return conf * (conf >= thr)

pose_methods = {
    'all, conf weights': lambda p1, p2, c, K: solve_pose(p1, p2, c, K),
    'top 400': lambda p1, p2, c, K: solve_pose(p1, p2, topk_weights(c, 400), K),
    'top 200': lambda p1, p2, c, K: solve_pose(p1, p2, topk_weights(c, 200), K),
    'top 100': lambda p1, p2, c, K: solve_pose(p1, p2, topk_weights(c, 100), K),
    'RANSAC 1px': lambda p1, p2, c, K: ransac_pose(p1, p2, c, K, thresh_px=1.0),
    'RANSAC 2px': lambda p1, p2, c, K: ransac_pose(p1, p2, c, K, thresh_px=2.0),
    'RANSAC 3px': lambda p1, p2, c, K: ransac_pose(p1, p2, c, K, thresh_px=3.0),
}

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation as Rot

from vo.config import torch_device, img_scale
from vo.geometry import scale_intrinsics
from vo.data import img_to_tensor
from vo.model import dino, imagenet_mean, imagenet_std
from vo.scale_head import geometry_features


# pose graph optimization
def pose_graph_optimize(T_init, edges, f_scale=2.0, max_nfev=100):
    # optimizes all camera poses to agree with the odometry and loop edges
    N = len(T_init)
    R0, p0 = T_init[:, :3, :3], T_init[:, :3, 3]
    ea = np.array([e[0] for e in edges])
    eb = np.array([e[1] for e in edges])
    Rm = np.stack([e[2][:3, :3] for e in edges])
    tm = np.stack([e[2][:3, 3] for e in edges])
    sr = np.array([e[3] for e in edges])[:, None]
    st = np.array([e[4] for e in edges])[:, None]
    def unpack(x):
        x = x.reshape(N - 1, 6)
        R = np.concatenate([R0[:1], R0[1:] @ Rot.from_rotvec(x[:, :3]).as_matrix()], 0)
        p = np.concatenate([p0[:1], p0[1:] + x[:, 3:]], 0)
        return R, p
    def residuals(x):
        R, p = unpack(x)
        Rb_T = R[eb].transpose(0, 2, 1)
        R_pred = Rb_T @ R[ea]
        t_pred = np.einsum('nij,nj->ni', Rb_T, p[ea] - p[eb])
        r_rot = Rot.from_matrix(Rm.transpose(0, 2, 1) @ R_pred).as_rotvec() / sr
        r_tr = (t_pred - tm) / st
        return np.concatenate([r_rot, r_tr], 1).ravel()
    S = lil_matrix((6 * len(edges), 6 * (N - 1)), dtype=int)
    for e, (a, b) in enumerate(zip(ea, eb)):
        for n in (a, b):
            if n > 0:
                S[6 * e:6 * e + 6, 6 * (n - 1):6 * n] = 1
    sol = least_squares(residuals, np.zeros(6 * (N - 1)), jac_sparsity=S, loss='soft_l1', f_scale=f_scale, max_nfev=max_nfev)
    R, p = unpack(sol.x)
    T = np.tile(np.eye(4), (N, 1, 1))
    T[:, :3, :3] = R
    T[:, :3, 3] = p
    per_edge = np.sqrt((residuals(sol.x).reshape(-1, 6) ** 2).sum(1))
    return T, per_edge

def pgo_with_loop_rejection(T_init, odo_edges, loop_edges, max_err=4.0, rounds=3):
    # optimize then drop loop edges with a large error and repeat
    loops = list(loop_edges)
    for round_idx in range(rounds):
        T, err = pose_graph_optimize(T_init, odo_edges + loops)
        loop_err = err[len(odo_edges):]
        keep = [l for l, e in zip(loops, loop_err) if e < max_err]
        if len(keep) == len(loops):
            break
        loops = keep
    if not loops:
        return T_init.copy(), []
    T, err = pose_graph_optimize(T_init, odo_edges + loops)
    return T, loops


# loop closure
slam_min_sep = 20 # keyframes (about 7s at gap 10)
slam_min_inliers = 150
odo_sigma_rot, loop_sigma_rot = np.deg2rad(3.0), np.deg2rad(3.0)

@torch.no_grad()
def keyframe_cls(seq, frames, batch=16):
    out = []
    for k in range(0, len(frames), batch):
        imgs = torch.stack([img_to_tensor(seq.image(f)) for f in frames[k:k + batch]]).to(torch_device)
        with torch.autocast(torch_device.type, dtype=torch.float16, enabled=torch_device.type == 'cuda'):
            cls = dino.forward_features((imgs - imagenet_mean) / imagenet_std)['x_norm_clstoken']
        out.append(F.normalize(cls.float(), dim=-1))
    return torch.cat(out)

@torch.no_grad()
def find_loops(seq, frames, predict, scale_head, batch=8):
    cls = keyframe_cls(seq, frames)
    sim = cls @ cls.T
    cands = [(int(sim[i, :i - slam_min_sep + 1].argmax()), i) for i in range(slam_min_sep, len(frames))]
    K = torch.from_numpy(scale_intrinsics(seq.K, img_scale)).float().to(torch_device)
    loops = []
    for k in range(0, len(cands), batch):
        chunk = cands[k:k + batch]
        img1 = torch.stack([img_to_tensor(seq.image(frames[j])) for j, i in chunk]).to(torch_device)
        img2 = torch.stack([img_to_tensor(seq.image(frames[i])) for j, i in chunk]).to(torch_device)
        with torch.autocast(torch_device.type, dtype=torch.float16, enabled=torch_device.type == 'cuda'):
            out = predict(img1, img2)
        Kb = K.expand(len(chunk), 3, 3)
        feats, sol = geometry_features(out, Kb)
        length = scale_head(out['f1'].float(), out['f2'].float(), feats).exp()
        n_inl = sol['inliers'].sum(1)
        for c, (j, i) in enumerate(chunk):
            if n_inl[c] >= slam_min_inliers:
                T = np.eye(4)
                T[:3, :3] = sol['R'][c].cpu().double().numpy()
                T[:3, 3] = sol['t'][c].cpu().double().numpy()
                loops.append({'j': j, 'i': i, 'T': T, 'length': length[c].item(), 'inliers': int(n_inl[c]), 'sim': sim[i, j].item()})
    return loops, len(cands)

def slam(r, loops, step_lengths, T_init, loop_length='head'):
    # builds the pose graph from odometry and loops and optimizes it
    odo = []
    for k, ((R, t), L) in enumerate(zip(r['rel'], step_lengths)):
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = t * L
        odo.append((k, k + 1, T, odo_sigma_rot, 0.3 * L + 0.01))
    loop_edges = []
    for l in loops:
        if loop_length == 'head':
            L = l['length']
        else:
            L = np.linalg.norm((np.linalg.inv(r['gt_T'][l['i']]) @ r['gt_T'][l['j']])[:3, 3])
        T = l['T'].copy()
        T[:3, 3] *= L
        loop_edges.append((l['j'], l['i'], T, loop_sigma_rot, 0.5 * L + 0.02))
    return pgo_with_loop_rejection(T_init, odo, loop_edges)

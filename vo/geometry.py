
import numpy as np
import torch
from vo.config import torch_device, img_scale, patch, grid_h, grid_w

# load data
def quat_to_rotmat_np(q):
    # quaternion qx qy qz qw to rotation matrix
    q = q/np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = np.moveaxis(q, -1, 0)
    R = np.stack([1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w),
                  2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w),
                  2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)], axis=-1)
    return R.reshape(q.shape[:-1] + (3, 3))

def poses_from_rows(rows):
    # rows of tx ty tz qx qy qz qw to 4x4 poses
    T = np.tile(np.eye(4), (len(rows), 1, 1))
    T[:, :3, :3] = quat_to_rotmat_np(rows[:, 3:7])
    T[:, :3, 3] = rows[:, :3]
    return T

# columns are the camera axes right down forward in the NED body frame
t_ned_cam = np.array([[0, 0, 1, 0],
                      [1, 0, 0, 0],
                      [0, 1, 0, 0],
                      [0, 0, 0, 1]], dtype=np.float64)

def relative_pose_np(T_w_c1, T_w_c2):
    return np.linalg.inv(T_w_c2) @ T_w_c1 # X_2 = R X_1 + t

def intrinsics(fx, fy, cx, cy):
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)

def scale_intrinsics(K, s):
    # intrinsics after resizing the image by factor s
    K = K.copy()
    K[0, 0] *= s
    K[1, 1] *= s
    K[0, 2] = (K[0, 2]+0.5) * s - 0.5
    K[1, 2] = (K[1, 2]+0.5) * s - 0.5
    return K

def resized_to_orig(p, s=img_scale):
    return (p+0.5)/s -0.5

def orig_to_resized(p, s=img_scale):
    return (p+0.5)*s -0.5

def rot_angle_np(R):
    return np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))

# torch
def skew(v):
    # cross product matrix of v
    z = torch.zeros_like(v[..., 0])
    return torch.stack([torch.stack([z, -v[..., 2], v[..., 1]], -1),
                        torch.stack([v[..., 2], z, -v[..., 0]], -1),
                        torch.stack([-v[..., 1], v[..., 0], z], -1)], -2)

def rotation_error_deg(R1, R2):
    # angle of R1^T R2
    R = (R1.transpose(-1, -2) @ R2).double()
    cos = (R.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    sin = torch.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1).norm(dim=-1) / 2
    return torch.rad2deg(torch.atan2(sin, cos)).float()

def direction_error_deg(t1, t2):
    t1, t2 = torch.broadcast_tensors(t1.double(), t2.double())
    return torch.rad2deg(torch.atan2(torch.cross(t1, t2, dim=-1).norm(dim=-1), (t1 * t2).sum(-1))).float()

def patch_centers(device='cpu'):
    # patch centers x y in resized image pixels in the same order as the ViT tokens
    r, c = torch.meshgrid(torch.arange(grid_h, device=device), torch.arange(grid_w, device=device), indexing='ij')
    xy = torch.stack([c*patch + (patch-1)/2, r*patch + (patch-1)/2], dim=-1)
    return xy.reshape(-1, 2).float()

centers = patch_centers(torch_device)

def invert_rigid(T):
    R, t = T[:, :3, :3], T[:, :3, 3:]
    Rt = R.transpose(1, 2)
    top = torch.cat([Rt, -Rt @ t], 2)
    bottom = torch.tensor([0., 0., 0., 1.], device=T.device, dtype=T.dtype).expand(len(T), 1, 4)
    return torch.cat([top, bottom], 1)

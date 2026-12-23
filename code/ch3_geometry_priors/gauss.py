# -*- coding: utf-8 -*-
"""三维高斯表征：深度梯度初始化(3.3.4.1)、可微软泼溅渲染、几何先验约束优化(3-6)(3-7)"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as C


# ---------------------------- 四元数 ----------------------------

def quat_to_rot(q):
    q = F.normalize(q, dim=-1)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    r = torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)
    return r.view(-1, 3, 3)


def rot_to_quat(R):
    """批量旋转矩阵 -> 四元数（numpy，数值稳健版）。"""
    R = np.asarray(R, dtype=np.float64)
    n = len(R)
    q = np.zeros((n, 4), np.float64)
    tr = np.trace(R, axis1=1, axis2=2)
    for i in range(n):
        m = R[i]
        if tr[i] > 0:
            s = np.sqrt(tr[i] + 1.0) * 2
            q[i] = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s,
                    (m[1, 0] - m[0, 1]) / s]
        else:
            k = int(np.argmax(np.diag(m)))
            if k == 0:
                s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
                q[i] = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s,
                        (m[0, 2] + m[2, 0]) / s]
            elif k == 1:
                s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
                q[i] = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s,
                        (m[1, 2] + m[2, 1]) / s]
            else:
                s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
                q[i] = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s,
                        (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-12
    return q.astype(np.float32)


def frame_from_normal(nrm):
    """由法线构造局部正交基（z 轴沿法线）。"""
    n = nrm / (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12)
    a = np.tile(np.array([[1.0, 0, 0]], np.float32), (len(n), 1))
    bad = np.abs(n[:, 0]) > 0.9
    a[bad] = np.array([[0, 1.0, 0]], np.float32)
    u = np.cross(n, a)
    u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-12
    v = np.cross(n, u)
    return np.stack([u, v, n], axis=2).astype(np.float32)   # 列向量为基


# ---------------------------- 高斯集 ----------------------------

class Gaussians(nn.Module):
    def __init__(self, means, scales, rots, colors):
        super().__init__()
        self.means = nn.Parameter(torch.as_tensor(means, dtype=torch.float32))
        self.log_scales = nn.Parameter(torch.log(torch.as_tensor(scales, dtype=torch.float32)))
        self.quats = nn.Parameter(torch.as_tensor(rots, dtype=torch.float32))
        self.op_logit = nn.Parameter(torch.full((len(means), 1), 2.0))
        self.colors = nn.Parameter(torch.as_tensor(colors, dtype=torch.float32))

    @property
    def scales(self):
        return self.log_scales.exp().clamp(1e-3, 0.3)

    def normals(self):
        R = quat_to_rot(self.quats)
        return F.normalize(R[:, :, 2], dim=-1)


def init_gaussians(pts, nrms, colors, curv=None, scale_mul=1.0):
    """深度梯度（曲率代理）驱动各向异性协方差初始化：高梯度区域协方差更小。"""
    from scipy.spatial import cKDTree
    tree = cKDTree(pts)
    d, _ = tree.query(pts, k=min(9, len(pts)))
    base = d[:, 1:].mean(1)
    base = np.clip(base, 0.5 * np.median(base), 3.0 * np.median(base))
    if curv is None:
        curv = np.zeros(len(pts), np.float32)
    shrink = 1.0 / (1.0 + 2.0 * np.asarray(curv).reshape(-1))
    sxy = base * shrink * scale_mul
    sz = sxy * 0.35
    scales = np.stack([sxy, sz, sz], axis=1)                # 局部 z 轴沿法线
    R = frame_from_normal(np.asarray(nrms, np.float32))
    rots = rot_to_quat(R)
    return Gaussians(pts.astype(np.float32), scales.astype(np.float32), rots,
                     colors.astype(np.float32))


# ---------------------------- 可微软泼溅渲染 ----------------------------

def render_splat(means, scales, quats, opacity, colors, K, w2c, H, W, radius=3, near=0.05):
    N = len(means)
    dev = means.device
    R = w2c[:3, :3].to(dev)
    t = w2c[:3, 3].to(dev)
    cam = means @ R.t() + t
    z = cam[:, 2]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    zs = torch.where(z.abs() < near, torch.full_like(z, near), z)
    u = fx * cam[:, 0] / zs + cx
    v = fy * cam[:, 1] / zs + cy
    Rq = quat_to_rot(quats)
    M = Rq * scales.unsqueeze(1)
    cov3 = M @ M.transpose(1, 2)
    J = torch.zeros(N, 2, 3, device=dev)
    J[:, 0, 0] = fx / zs
    J[:, 0, 2] = -fx * cam[:, 0] / zs ** 2
    J[:, 1, 1] = fy / zs
    J[:, 1, 2] = -fy * cam[:, 1] / zs ** 2
    T = J @ R[:3, :3].unsqueeze(0)
    cov2 = T @ cov3 @ T.transpose(1, 2)
    cov2 = cov2 + torch.eye(2, device=dev).unsqueeze(0) * (0.35 ** 2)
    det = cov2[:, 0, 0] * cov2[:, 1, 1] - cov2[:, 0, 1] ** 2
    ok = (z > near) & (det > 1e-9)
    inv_det = 1.0 / det.clamp_min(1e-9)
    a = cov2[:, 1, 1] * inv_det
    b = -cov2[:, 0, 1] * inv_det
    c = cov2[:, 0, 0] * inv_det

    r = radius
    off = torch.arange(-r, r + 1, device=dev, dtype=torch.float32)
    dy, dx = torch.meshgrid(off, off, indexing="ij")
    dx = dx.reshape(-1)
    dy = dy.reshape(-1)
    Kp = dx.numel()

    px = (u.unsqueeze(1) + dx.unsqueeze(0))
    py = (v.unsqueeze(1) + dy.unsqueeze(0))
    ddx = px - u.unsqueeze(1)
    ddy = py - v.unsqueeze(1)
    q = a.unsqueeze(1) * ddx ** 2 + 2 * b.unsqueeze(1) * ddx * ddy + c.unsqueeze(1) * ddy ** 2
    w = opacity * torch.exp(-0.5 * q.clamp(max=30.0))       # (N,Kp)
    w = w * ok.float().unsqueeze(1)

    ix = px.round().long()
    iy = py.round().long()
    inside = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H) & (w > 1e-4)
    pix = (iy * W + ix).clamp(0, H * W - 1)
    pix = pix[inside]
    ww = w[inside]
    if pix.numel() == 0:
        z0 = torch.zeros(H * W, device=dev)
        return {"color": z0.view(H, W, 1).expand(H, W, 3), "depth": z0.view(H, W),
                "normal": z0.view(H, W, 1).expand(H, W, 3), "alpha": z0.view(H, W),
                "cov": z0.view(H, W)}
    gid = inside.nonzero(as_tuple=False)[:, 0]
    col = colors[gid]
    zz = z[gid]
    nrm = F.normalize(quat_to_rot(quats)[:, :, 2], dim=-1)[gid]

    den = torch.zeros(H * W, device=dev).index_add_(0, pix, ww)
    num_c = torch.zeros(H * W, 3, device=dev).index_add_(0, pix, ww.unsqueeze(1) * col)
    num_z = torch.zeros(H * W, device=dev).index_add_(0, pix, ww * zz)
    num_n = torch.zeros(H * W, 3, device=dev).index_add_(0, pix, ww.unsqueeze(1) * nrm)
    dd = den.clamp_min(1e-8)
    out = {
        "color": (num_c / dd.unsqueeze(1)).view(H, W, 3),
        "depth": (num_z / dd).view(H, W),
        "normal": F.normalize((num_n / dd.unsqueeze(1)).view(H, W, 3), dim=-1),
        "alpha": (1.0 - torch.exp(-den)).view(H, W),
        "cov": den.view(H, W),
    }
    return out


# ---------------------------- 优化（式3-6/3-7） ----------------------------

def _reproj_consistency(render_v, rgb_v, dep_v, K, w2c_v, w2c_in, H, W, maskv):
    """把虚拟视角渲染的深度反投影后重投影回输入视角，与输入观测比灰度一致性。"""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    vs, us = torch.meshgrid(torch.arange(H, device=dep_v.device),
                            torch.arange(W, device=dep_v.device), indexing="ij")
    z = dep_v
    cam = torch.stack([(us - cx) * z / fx, (vs - cy) * z / fy, z], -1)
    Rw, tw = w2c_v[:3, :3], w2c_v[:3, 3]
    world = (cam - tw) @ Rw
    Ri, ti = w2c_in[:3, :3], w2c_in[:3, 3]
    cam_i = world @ Ri.t() + ti
    zi = cam_i[..., 2]
    ui = fx * cam_i[..., 0] / zi.clamp_min(1e-3) + cx
    vi = fy * cam_i[..., 1] / zi.clamp_min(1e-3) + cy
    gx = (ui / (W - 1)) * 2 - 1
    gy = (vi / (H - 1)) * 2 - 1
    grid = torch.stack([gx, gy], -1).unsqueeze(0)
    samp = F.grid_sample(rgb_v.permute(2, 0, 1).unsqueeze(0), grid,
                         align_corners=True, padding_mode="border")[0].permute(1, 2, 0)
    valid = (maskv > 0) & (zi > 1e-3) & (gx.abs() <= 1) & (gy.abs() <= 1)
    if valid.sum() < 16:
        return samp.sum() * 0.0
    return (samp - render_v["color"])[valid].abs().mean()


def optimize_gaussians(g, rgb_in, D_in, N_in, mask_in, K, w2c, H, W,
                       iters=200, lr=0.01, virtual_deg=6.0, log_every=0):
    """式(3-6) RGB+深度+法线；式(3-7) 虚拟视角重投影一致性。"""
    from .camera import look_at_cv, orbit_eye
    dev = g.means.device
    img = torch.as_tensor(rgb_in, dtype=torch.float32, device=dev) / 255.0
    Dt = torch.as_tensor(D_in, dtype=torch.float32, device=dev)
    Nt = torch.as_tensor(N_in, dtype=torch.float32, device=dev)
    Mt = torch.as_tensor((mask_in > 0).astype(np.float32), device=dev)
    Kt = torch.as_tensor(K, dtype=torch.float32, device=dev)
    w2c_t = torch.as_tensor(w2c, dtype=torch.float32, device=dev)

    # 虚拟视角相机（几何驱动的虚拟视角；生成先验缺失时的等价替代）
    if virtual_deg > 0:
        R = w2c[:3, :3]
        eye = -R.T @ w2c[:3, 3]
        dist = float(np.linalg.norm(eye))
        az = float(np.arctan2(eye[2], eye[0]))
        el = float(np.arcsin(np.clip(eye[1] / max(dist, 1e-6), -1, 1)))
        eye_v = orbit_eye(az + np.deg2rad(virtual_deg), el, dist).astype(np.float32)
        w2c_v = torch.as_tensor(look_at_cv(eye_v), dtype=torch.float32, device=dev)
        rv = render_splat(g.means, g.scales, g.quats, torch.sigmoid(g.op_logit),
                          torch.sigmoid(g.colors), Kt, w2c_v, H, W)
        # 虚拟视角的渲染结果作为“固定参照”，必须先 detach：
        # 否则每轮 backward 都会回溯到同一张初始计算图，第二轮即报 freed graph
        rgb_v, dep_v = rv["color"].detach(), rv["depth"].detach()
        maskv = (rv["alpha"].detach() > 0.05).float()
    else:
        w2c_v = w2c_t

    params = [g.means, g.log_scales, g.quats, g.op_logit, g.colors]
    opt = torch.optim.Adam(params, lr=lr)
    hist = []
    for it in range(iters):
        out = render_splat(g.means, g.scales, g.quats, torch.sigmoid(g.op_logit),
                           torch.sigmoid(g.colors), Kt, w2c_t, H, W)
        l_rgb = ((out["color"] - img).abs().mean(-1) * Mt).sum() / Mt.sum().clamp_min(1)
        l_dep = ((out["depth"] - Dt).abs() * Mt * (out["alpha"] > 0.05)).sum() / Mt.sum().clamp_min(1)
        nm = Mt * (out["alpha"] > 0.05).float()
        l_nor = ((1.0 - (out["normal"] * Nt).sum(-1).clamp(-1, 1)) * nm).sum() / nm.sum().clamp_min(1)
        l_rep = _reproj_consistency(out, rgb_v, dep_v, Kt, w2c_v, w2c_t, H, W, maskv) \
            if virtual_deg > 0 else out["depth"].sum() * 0.0
        loss = (C.W_GAUSS_RGB * l_rgb + C.W_GAUSS_DEPTH * l_dep
                + C.W_GAUSS_NORMAL * l_nor + C.W_REPROJ * l_rep)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        hist.append([float(l_rgb), float(l_dep), float(l_nor), float(l_rep)])
        if log_every and (it + 1) % log_every == 0:
            print("  it %d  rgb %.4f dep %.4f nor %.4f rep %.4f"
                  % (it + 1, hist[-1][0], hist[-1][1], hist[-1][2], hist[-1][3]), flush=True)
    with torch.no_grad():
        pts = g.means.detach().cpu().numpy().astype(np.float32)
        nrm = g.normals().detach().cpu().numpy().astype(np.float32)
    return pts, nrm, hist

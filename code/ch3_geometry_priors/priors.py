# -*- coding: utf-8 -*-
"""几何先验：单目深度（ZoeDepth）→ 法线分支 → 边界 → 深度—法线联合优化(式3-1)"""
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as C


# ============================ 深度先验 ============================

class DepthPrior:
    """ZoeDepth 单目深度（度量深度头）。权重缺失时抛出明确错误。"""

    def __init__(self, model_id=C.ZOE_MODEL, device="cuda"):
        os.environ.setdefault("HF_ENDPOINT", C.HF_ENDPOINT)
        from transformers import DPTImageProcessor, ZoeDepthForDepthEstimation
        self.device = device
        # ZoeDepth 官方仓库不带 preprocessor_config，用 DPT 处理器等价替代
        self.proc = DPTImageProcessor(size={"height": 384, "width": 384},
                                      ensure_multiple_of=32, keep_aspect_ratio=True)
        self.model = ZoeDepthForDepthEstimation.from_pretrained(model_id).to(device).eval()

    @torch.no_grad()
    def predict(self, rgb_u8):
        from PIL import Image
        H, W = rgb_u8.shape[:2]
        img = Image.fromarray(rgb_u8)
        inp = self.proc(images=img, return_tensors="pt").to(self.device)
        out = self.model(**inp)
        d = out.predicted_depth
        if d.dim() == 3:
            d = d.unsqueeze(1)
        d = F.interpolate(d, size=(H, W), mode="bicubic", align_corners=False)[0, 0]
        return d.clamp_min(1e-3).float()


def align_depth_to_object(depth, mask, dist, radius=C.TARGET_RADIUS):
    """把任意尺度深度对齐到物体坐标（相机 z ≈ dist 附近）。

    单视图绝对尺度不可观测。这里只做**各向同性缩放**：把掩膜内深度的中位数
    平移到已知相机距离 dist，从而保持深度的相对起伏（若把可见深度跨度硬拉伸到
    整个球半径区间，前视器物的横向尺寸与纵深比例会被破坏）。
    评价阶段预测点云与 GT 点云都会再做归一化，故该映射只提供一致的相机几何。
    """
    v = depth[mask > 0]
    if v.numel() < 16:
        return depth
    med = torch.median(v)
    if float(med) < 1e-6:
        return depth
    return depth * (float(dist) / float(med))


# ============================ 法线分支 ============================

class StripPool(nn.Module):
    """水平/垂直条带池化（对应论文 3.3.2.2 的方向条带池化）。"""

    def __init__(self, ch):
        super().__init__()
        self.h = nn.Conv2d(ch, ch, (1, 7), padding=(0, 3), groups=ch)
        self.v = nn.Conv2d(ch, ch, (7, 1), padding=(3, 0), groups=ch)
        self.fuse = nn.Conv2d(ch * 2, ch, 1)

    def forward(self, x):
        ph = F.adaptive_avg_pool2d(x, (None, 1))
        pv = F.adaptive_avg_pool2d(x, (1, None))
        ph = self.h(ph).expand_as(x)
        pv = self.v(pv).expand_as(x)
        return x + self.fuse(torch.cat([ph, pv], 1))


class NormalNet(nn.Module):
    """RGB -> 相机系单位法线（编码器 + 条带池化 + 高频边缘分支 + 解码器）。"""

    def __init__(self, base=32):
        super().__init__()
        self.e1 = nn.Sequential(nn.Conv2d(3, base, 3, 2, 1), nn.GroupNorm(4, base), nn.SiLU())
        self.e2 = nn.Sequential(nn.Conv2d(base, base * 2, 3, 2, 1), nn.GroupNorm(8, base * 2),
                                nn.SiLU(), StripPool(base * 2))
        self.e3 = nn.Sequential(nn.Conv2d(base * 2, base * 4, 3, 2, 1), nn.GroupNorm(8, base * 4),
                                nn.SiLU(), StripPool(base * 4))
        self.e4 = nn.Sequential(nn.Conv2d(base * 4, base * 8, 3, 2, 1), nn.GroupNorm(8, base * 8),
                                nn.SiLU())
        self.hf = nn.Conv2d(3, base, 3, 1, 1)          # 高频边缘分支（输入为 RGB 梯度）
        self.d3 = nn.Sequential(nn.Conv2d(base * 8 + base * 4, base * 4, 3, 1, 1),
                                nn.GroupNorm(8, base * 4), nn.SiLU())
        self.d2 = nn.Sequential(nn.Conv2d(base * 4 + base * 2, base * 2, 3, 1, 1),
                                nn.GroupNorm(8, base * 2), nn.SiLU())
        self.d1 = nn.Sequential(nn.Conv2d(base * 2 + base, base, 3, 1, 1),
                                nn.GroupNorm(4, base), nn.SiLU())
        self.out = nn.Conv2d(base, 3, 3, 1, 1)

    def forward(self, rgb):
        g = rgb.mean(1, keepdim=True)
        gx = F.pad(g[:, :, :, 1:] - g[:, :, :, :-1], (0, 1, 0, 0))
        gy = F.pad(g[:, :, 1:, :] - g[:, :, :-1, :], (0, 0, 0, 1))
        hf = self.hf(torch.cat([gx, gy, g], 1))
        hf = F.interpolate(hf, scale_factor=0.5, mode="bilinear", align_corners=False)
        x1 = self.e1(rgb)
        x2 = self.e2(x1)
        x3 = self.e3(x2)
        x4 = self.e4(x3)
        y3 = self.d3(torch.cat([F.interpolate(x4, size=x3.shape[-2:], mode="nearest"), x3], 1))
        y2 = self.d2(torch.cat([F.interpolate(y3, size=x2.shape[-2:], mode="nearest"), x2], 1))
        y1 = self.d1(torch.cat([F.interpolate(y2, size=x1.shape[-2:], mode="nearest"),
                                x1 + hf], 1))
        n = self.out(F.interpolate(y1, scale_factor=2, mode="bilinear", align_corners=False))
        n = F.normalize(n, dim=1, eps=1e-6)
        # 朝向相机：z 分量取负
        return n * torch.where(n[:, 2:3] > 0, -1.0, 1.0)


# ============================ 边界 ============================

def boundary_map(rgb_u8, depth_np, mask_np, dilate=1):
    import cv2
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
    c = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 40, 110)
    d = depth_np.astype(np.float32).copy()
    d[mask_np == 0] = 0
    gx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3)
    g = np.sqrt(gx ** 2 + gy ** 2)
    g = g / max(float(np.quantile(g[mask_np > 0], 0.99)) if (mask_np > 0).any() else 1.0, 1e-6)
    de = (g > 0.35).astype(np.uint8) * 255
    b = np.maximum(c, de)
    b = (b * (mask_np > 0)).astype(np.uint8)
    if dilate > 0:
        b = cv2.dilate(b, np.ones((2 * dilate + 1, 2 * dilate + 1), np.uint8))
    return b.astype(np.uint8)


# ============================ 深度—法线联合优化（式3-1） ============================

def normals_from_depth(D, K, mask=None):
    """可微：深度 -> 相机系单位法线。D:(B,H,W)"""
    B, H, W = D.shape
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    us = torch.arange(W, device=D.device, dtype=D.dtype).view(1, 1, W)
    vs = torch.arange(H, device=D.device, dtype=D.dtype).view(1, H, 1)
    X = (us - cx) * D / fx
    Y = (vs - cy) * D / fy
    P = torch.stack([X, Y, D], dim=1)                      # (B,3,H,W)
    du = torch.zeros_like(P)
    dv = torch.zeros_like(P)
    du[:, :, :, 1:-1] = P[:, :, :, 2:] - P[:, :, :, :-2]
    du[:, :, :, 0] = P[:, :, :, 1] - P[:, :, :, 0]
    du[:, :, :, -1] = P[:, :, :, -1] - P[:, :, :, -2]
    dv[:, :, 1:-1, :] = P[:, :, 2:, :] - P[:, :, :-2, :]
    dv[:, :, 0, :] = P[:, :, 1, :] - P[:, :, 0, :]
    dv[:, :, -1, :] = P[:, :, -1, :] - P[:, :, -2, :]
    n = torch.cross(du, dv, dim=1)
    n = n / n.norm(dim=1, keepdim=True).clamp_min(1e-9)
    n = n * torch.where(n[:, 2:3] > 0, -1.0, 1.0)
    return n


def normals_from_depth_np(D, K, mask=None):
    """numpy 版：深度 -> 相机系单位法线（法线分支不可用时的兜底）。"""
    import numpy as np
    Dt = torch.from_numpy(np.ascontiguousarray(D)).float()
    n = normals_from_depth(Dt[None], K)[0].permute(1, 2, 0).numpy()
    if mask is not None:
        n = n * (mask[..., None] > 0)
    return n.astype(np.float32)


def foreground_mask(rgb_u8, thr=248, min_ratio=0.02):
    """由 RGB（白底渲染图）估计前景掩膜，替代真值掩膜以避免信息泄漏。"""
    import cv2
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
    m = (gray < thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return m
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = np.zeros_like(m)
    for j in np.argsort(-areas)[:2]:
        if areas[j] >= min_ratio * m.size:
            keep[lab == j + 1] = 1
    return keep.astype(np.uint8)


def refine_depth_normal(depth0, normal0, rgb_u8, mask, boundary, K,
                        iters=C.DEPTH_ITERS, lr=C.DEPTH_LR, device="cuda",
                        use_boundary=True):
    """式(3-1)：数据保真 + 深度—法线一致性 + 边缘保持平滑。

    use_boundary=False 时平滑项不再受边界掩膜保护（用于“去边界先验”消融）。
    """
    H, W = depth0.shape
    D0 = torch.from_numpy(depth0).float().to(device).view(1, H, W)
    N0 = torch.from_numpy(normal0).float().to(device).permute(2, 0, 1).view(1, 3, H, W)
    M = torch.from_numpy((mask > 0).astype(np.float32)).to(device).view(1, H, W)
    if use_boundary:
        Bm = 1.0 - torch.from_numpy((boundary > 0).astype(np.float32)).to(device).view(1, H, W)
    else:
        Bm = torch.ones_like(M)
    gray = torch.from_numpy(rgb_u8.astype(np.float32).mean(-1) / 255.0).to(device).view(1, H, W)
    gx = torch.zeros_like(gray)
    gy = torch.zeros_like(gray)
    gx[:, :, 1:] = gray[:, :, 1:] - gray[:, :, :-1]
    gy[:, 1:, :] = gray[:, 1:, :] - gray[:, :-1, :]
    wI = torch.exp(-(gx.abs() + gy.abs()) / 0.12)

    Dp = nn.Parameter(D0.clone())
    opt = torch.optim.Adam([Dp], lr=lr)
    for _ in range(iters):
        D = Dp.clamp(1e-3, 10.0)
        n = normals_from_depth(D, K)
        l_data = ((D - D0).abs() * M).sum() / M.sum().clamp_min(1)
        l_nor = ((1.0 - (n * N0).sum(1, keepdim=True)) * M).sum() / M.sum().clamp_min(1)
        dx = (D[:, :, 1:] - D[:, :, :-1]).abs()
        dy = (D[:, 1:, :] - D[:, :-1, :]).abs()
        l_smo = ((dx * wI[:, :, 1:] * Bm[:, :, 1:]).sum()
                 + (dy * wI[:, 1:, :] * Bm[:, 1:, :]).sum()) / M.sum().clamp_min(1)
        loss = C.W_DEPTH_DATA * l_data + C.W_DEPTH_NORMAL * l_nor + C.W_DEPTH_SMOOTH * l_smo
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        D = Dp.clamp(1e-3, 10.0)
        n = normals_from_depth(D, K)
    return (D[0].detach().cpu().numpy().astype(np.float32),
            n[0].permute(1, 2, 0).detach().cpu().numpy().astype(np.float32))

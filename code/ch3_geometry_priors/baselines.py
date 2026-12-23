# -*- coding: utf-8 -*-
"""四个对比基线的同协议重实现（单视图 224×224 -> 16384 点）

Pixel2Mesh / Pix2Vox / AtlasNet / SRN 的原实现依赖各自训练细节与预训练权重，
本章统一以"同一数据划分 + 同一输入尺寸 + 同一 Chamfer 监督 + 同一评价脚本"重实现，
用于跨表示路线的相对比较（论文 3.4.1 已声明该口径）。
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    def __init__(self, out=256):
        super().__init__()
        def blk(a, b, s=2):
            return nn.Sequential(nn.Conv2d(a, b, 3, s, 1), nn.GroupNorm(8, b), nn.SiLU())
        self.net = nn.Sequential(blk(3, 32), blk(32, 64), blk(64, 128), blk(128, 256))
        self.out = nn.Linear(256, out)

    def forward(self, x):
        h = self.net(x)
        return self.out(h.mean(dim=(2, 3)))


# ---------------------------- Pix2Vox ----------------------------

class Pix2Vox(nn.Module):
    def __init__(self, res=32, out_pts=16384):
        super().__init__()
        self.res = res
        self.enc = Encoder(256)
        self.fc = nn.Linear(256, 4 ** 3 * 128)
        def up(a, b):
            return nn.Sequential(nn.ConvTranspose3d(a, b, 4, 2, 1), nn.GroupNorm(8, b), nn.SiLU())
        self.dec = nn.Sequential(up(128, 128), up(128, 64), up(64, 32),
                                 nn.Conv3d(32, 1, 3, 1, 1))
        self.out_pts = out_pts

    def occupancy(self, rgb):
        g = self.enc(rgb)
        h = self.fc(g).view(-1, 128, 4, 4, 4)
        return self.dec(h)[:, 0]                       # (B,res,res,res) logits

    def forward(self, rgb):
        occ = torch.sigmoid(self.occupancy(rgb))
        res = self.res
        B = occ.shape[0]
        lin = torch.linspace(-0.5, 0.5, res, device=rgb.device)
        zz, yy, xx = torch.meshgrid(lin, lin, lin, indexing="ij")
        grid = torch.stack([xx, yy, zz], -1).view(1, -1, 3).expand(B, -1, -1)
        p = occ.view(B, -1)
        outs = []
        for b in range(B):
            # 表面体素：自身占据且六邻域中存在空体素
            o = occ[b]
            pad = F.pad(o[None, None], (1, 1, 1, 1, 1, 1), value=0)[0, 0]
            nb_min = torch.stack([pad[1:-1, 1:-1, :-2], pad[1:-1, 1:-1, 2:],
                                  pad[1:-1, :-2, 1:-1], pad[1:-1, 2:, 1:-1],
                                  pad[:-2, 1:-1, 1:-1], pad[2:, 1:-1, 1:-1]]).amin(0)
            surf = (o > 0.5) & (nb_min < 0.5)
            if surf.sum() < 32:
                surf = o > torch.quantile(o.reshape(-1), 0.97)
            idx = surf.reshape(-1).nonzero(as_tuple=False)[:, 0]
            pts = grid[b][idx]
            sel = torch.randint(0, len(pts), (self.out_pts,), device=rgb.device)
            pts = pts[sel]
            jit = (torch.rand(len(pts), 3, device=rgb.device) - 0.5) / res
            outs.append(pts + jit)
        return torch.stack(outs)


# ---------------------------- Pixel2Mesh ----------------------------

def icosphere(subdiv=2):
    import trimesh
    m = trimesh.creation.icosphere(subdivisions=subdiv, radius=0.4)
    return torch.tensor(m.vertices, dtype=torch.float32)


class Pixel2Mesh(nn.Module):
    def __init__(self, stages=3, out_pts=16384):
        super().__init__()
        import trimesh
        self.enc = Encoder(256)
        m = trimesh.creation.icosphere(subdivisions=2, radius=0.4)
        self.register_buffer("template", torch.tensor(m.vertices, dtype=torch.float32))
        self.register_buffer("faces", torch.tensor(m.faces, dtype=torch.long))
        self.stages = nn.ModuleList([
            nn.Sequential(nn.Linear(3 + 256, 128), nn.SiLU(), nn.Linear(128, 3))
            for _ in range(stages)])
        self.out_pts = out_pts

    def forward(self, rgb):
        g = self.enc(rgb)
        B = g.shape[0]
        verts = self.template.unsqueeze(0).expand(B, -1, -1)
        for st in self.stages:
            h = torch.cat([verts, g.unsqueeze(1).expand(-1, verts.shape[1], -1)], -1)
            verts = verts + 0.12 * torch.tanh(st(h))
        # 表面采样到固定点数
        from .geometry import sample_bary, interp_points
        fi, w = sample_bary(self.faces.detach().cpu().numpy(), self.out_pts, seed=0)
        fi_t = torch.as_tensor(fi, device=rgb.device)
        w_t = torch.as_tensor(w, device=rgb.device)
        return interp_points(verts, self.faces.to(rgb.device), fi_t, w_t)


# ---------------------------- AtlasNet ----------------------------

class AtlasNet(nn.Module):
    def __init__(self, n_patch=25, grid=32, out_pts=16384):
        super().__init__()
        self.enc = Encoder(256)
        self.n_patch = n_patch
        self.grid = grid
        self.mlp = nn.Sequential(nn.Linear(2 + 256, 256), nn.SiLU(),
                                 nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 3))
        self.out_pts = out_pts

    def forward(self, rgb):
        g = self.enc(rgb)
        B = g.shape[0]
        lin = torch.linspace(0, 1, self.grid, device=rgb.device)
        u, v = torch.meshgrid(lin, lin, indexing="ij")
        uv = torch.stack([u.reshape(-1), v.reshape(-1)], -1)
        uv = uv.repeat(self.n_patch, 1).unsqueeze(0).expand(B, -1, -1)
        gg = g.unsqueeze(1).expand(-1, uv.shape[1], -1)
        pts = self.mlp(torch.cat([uv, gg], -1)) * 0.45
        sel = torch.randint(0, pts.shape[1], (self.out_pts,), device=rgb.device)
        return pts[:, sel]


# ---------------------------- SRN ----------------------------

class SRN(nn.Module):
    """隐式占据场 + 水平集提取（原 SRN 以可微渲染监督，此处以占据监督重实现）。"""

    def __init__(self, res=64, out_pts=16384):
        super().__init__()
        self.enc = Encoder(256)
        self.res = res
        self.out_pts = out_pts
        self.mlp = nn.Sequential(nn.Linear(3 + 12 + 256, 256), nn.SiLU(),
                                 nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 1))

    def logits(self, rgb, xyz):
        g = self.enc(rgb)
        N = xyz.shape[1]
        pe = torch.cat([torch.sin(xyz * (f * np.pi)) for f in (1.0, 2.0, 4.0, 8.0)], -1)
        h = torch.cat([xyz, pe, g.unsqueeze(1).expand(-1, N, -1)], -1)
        return self.mlp(h)[..., 0]

    def forward(self, rgb):
        res = self.res
        B = rgb.shape[0]
        lin = torch.linspace(-0.5, 0.5, res, device=rgb.device)
        zz, yy, xx = torch.meshgrid(lin, lin, lin, indexing="ij")
        grid = torch.stack([xx, yy, zz], -1).reshape(1, -1, 3).expand(B, -1, -1)
        occ = torch.sigmoid(self.logits(rgb, grid))     # (B,G)
        outs = []
        for b in range(B):
            o = occ[b].view(res, res, res)
            try:
                from skimage.measure import marching_cubes
                vol = (o - 0.5).detach().cpu().numpy()
                if vol.min() < 0 < vol.max():
                    v, f, _, _ = marching_cubes(vol, 0.5)
                    v = v / (res - 1) - 0.5
                    import trimesh
                    m = trimesh.Trimesh(v, f, process=False)
                    p, _ = trimesh.sample.sample_surface(m, self.out_pts)
                    outs.append(torch.as_tensor(p, dtype=torch.float32, device=rgb.device))
                    continue
            except Exception:
                pass
            # 兜底：取接近 0.5 的格点
            d = (o.reshape(-1) - 0.5).abs()
            idx = d.topk(self.out_pts, largest=False).indices
            outs.append(grid[b][idx])
        return torch.stack(outs)


REGISTRY = {"p2m": Pixel2Mesh, "pix2vox": Pix2Vox, "atlasnet": AtlasNet, "srn": SRN}


def build(name):
    return REGISTRY[name]()

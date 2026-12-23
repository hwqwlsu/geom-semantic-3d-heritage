# -*- coding: utf-8 -*-
"""双分支重建架构（论文 3.3.3.1）：点云几何分支 + 网格拓扑分支 + 误差预测融合"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .geometry import interp_points, vertex_normals


def knn_idx(x, k):
    d = torch.cdist(x, x)
    return d.topk(k, dim=-1, largest=False).indices


class EdgeConv(nn.Module):
    def __init__(self, cin, cout, k=8):
        super().__init__()
        self.k = k
        self.mlp = nn.Sequential(nn.Linear(2 * cin, cout), nn.SiLU(),
                                 nn.Linear(cout, cout), nn.SiLU())

    def forward(self, x):
        B, N, _ = x.shape
        idx = knn_idx(x, min(self.k, N))
        nb = torch.gather(x, 1, idx.reshape(B, -1, 1).expand(-1, -1, x.shape[-1]))
        nb = nb.view(B, N, self.k, -1)
        c = x.unsqueeze(2).expand(-1, -1, self.k, -1)
        h = self.mlp(torch.cat([c, nb - c], -1))
        return h.max(dim=2).values


class PointBranch(nn.Module):
    """点云几何分支：MLP 编码 + 最大池化聚合全局几何特征。"""

    def __init__(self, cin=8, width=128, gout=256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(cin, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(width + gout, width), nn.SiLU())
        self.gout = nn.Linear(width, gout)

    def forward(self, f):
        h = self.mlp(f)                                  # (B,N,W)
        g = h.max(dim=1).values                          # (B,W)
        g = self.gout(g)
        gx = g.unsqueeze(1).expand(-1, h.shape[1], -1)
        return self.head(torch.cat([h, gx], -1)), g      # (B,N,W), (B,G)


class MeshBranch(nn.Module):
    """网格拓扑分支：EdgeConv 编码顶点连接关系与曲率。"""

    def __init__(self, cin=7, width=128, gout=256, k=8):
        super().__init__()
        self.inp = nn.Linear(cin, width)
        self.c1 = EdgeConv(width, width, k)
        self.c2 = EdgeConv(width, width, k)
        self.c3 = EdgeConv(width, width, k)
        self.gout = nn.Linear(width, gout)

    def forward(self, f):
        x = self.inp(f)
        for c in (self.c1, self.c2, self.c3):
            x = x + c(x)
        g = self.gout(x.max(dim=1).values + x.mean(dim=1))
        return x, g                                      # (B,V,W), (B,G)


class DualBranch(nn.Module):
    """融合两支特征，预测网格顶点偏移与表面细粒度残差（误差预测 MLP）。

    use_mesh=False 时退化为单支路（表3.2 “去掉双分支”变体）：顶点特征由点云
    分支特征最近邻上采样得到，无网格拓扑编码。
    """

    def __init__(self, width=128, gout=256, use_mesh=True):
        super().__init__()
        self.use_mesh = use_mesh
        self.pb = PointBranch(cin=8, width=width, gout=gout)
        self.mb = MeshBranch(cin=7, width=width, gout=gout) if use_mesh else None
        self.fuse = nn.Sequential(nn.Linear(2 * gout, gout), nn.SiLU(),
                                  nn.Linear(gout, gout), nn.SiLU())
        self.v_off = nn.Sequential(nn.Linear(width + gout, width), nn.SiLU(),
                                   nn.Linear(width, 3))
        self.r_off = nn.Sequential(nn.Linear(width + gout, width), nn.SiLU(),
                                   nn.Linear(width, 3))
        self.off_scale = 0.06

    def forward(self, pfeat, vfeat, verts, faces, pdense, vidx):
        ph, pg = self.pb(pfeat)
        if self.use_mesh:
            vh, vg = self.mb(vfeat)
        else:
            _, nn_idx = torch.cdist(verts, pfeat[..., :3]).topk(1, largest=False)
            nn_idx = nn_idx[..., 0]
            vh = torch.gather(ph, 1, nn_idx.unsqueeze(-1).expand(-1, -1, ph.shape[-1]))
            vg = pg
        g = self.fuse(torch.cat([pg, vg], -1))           # (B,G)
        gv = g.unsqueeze(1).expand(-1, vh.shape[1], -1)
        dv = torch.tanh(self.v_off(torch.cat([vh, gv], -1))) * self.off_scale
        verts_new = verts + dv
        # 稠密点：继承最近粗顶点的偏移 + 逐点细粒度残差
        dv_dense = dv[0][vidx]                           # (N,3)
        fpts = vh[0][vidx]                               # (N,W)
        gp = g[0].unsqueeze(0).expand(fpts.shape[0], -1)
        res = self.r_off(torch.cat([fpts, gp], -1))
        pts = pdense + dv_dense + torch.tanh(res) * (self.off_scale * 0.25)
        return {"verts": verts_new, "pts": pts[None], "dv": dv, "res": res}


# ---------------------------- 特征构造 ----------------------------

def vertex_curvature(verts, faces):
    """顶点曲率代理：1 - 邻接面法线一致性（numpy -> tensor）。"""
    import numpy as np
    v = verts[0].detach().cpu().numpy()
    f = faces
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(b - a, c - a)
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-9)
    acc = np.zeros_like(v)
    cnt = np.zeros(len(v))
    for j in range(3):
        np.add.at(acc, f[:, j], fn)
        np.add.at(cnt, f[:, j], 1.0)
    cnt[cnt == 0] = 1
    mean_n = acc / cnt[:, None]
    mean_n /= np.maximum(np.linalg.norm(mean_n, axis=1, keepdims=True), 1e-9)
    cur = np.zeros(len(v))
    for j in range(3):
        cur[f[:, j]] += 1.0 - np.abs((fn * mean_n[f[:, j]]).sum(1))
    cur /= cnt
    return torch.from_numpy(cur.astype(np.float32))


def build_features(pts, nrms, verts, faces, curv):
    """点云/网格两支的输入特征（均为单样本，返回带 batch 维）。"""
    faces = torch.as_tensor(faces).long()
    c = pts.mean(0, keepdim=True)
    with torch.no_grad():
        D = torch.cdist(pts, pts)
        k = min(16, len(pts))
        vals, idx = D.topk(k, largest=False)
        dens = 1.0 / (vals[:, 1:].mean(1, keepdim=True) + 1e-6)
        dens = (dens - dens.min()) / (dens.max() - dens.min() + 1e-9)
        nb = nrms[idx[:, 1:]]
        pcurv = 1.0 - (nb * nrms.unsqueeze(1)).abs().sum(-1).mean(1, keepdim=True)
        del D
    pfeat = torch.cat([pts - c, nrms, dens, pcurv], 1)
    vfeat = torch.cat([verts - c, vertex_normals(verts[None], faces)[0],
                       curv.unsqueeze(1)], 1)
    return pfeat.unsqueeze(0), vfeat.unsqueeze(0)

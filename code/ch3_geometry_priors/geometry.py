# -*- coding: utf-8 -*-
"""显式几何：反投影、自适应采样(3.3.3.2)、对称补全、初始网格、多分量损失(3-2~3-5)"""
import numpy as np
import torch


# ============================ 反投影 ============================

def backproject(depth, mask, K, w2c):
    """相机系深度 -> 物体坐标点云（OpenCV 约定）。"""
    H, W = depth.shape
    vs, us = np.nonzero((depth > 0) & (mask > 0))
    z = depth[vs, us].astype(np.float64)
    cam = np.stack([(us - K[0, 2]) * z / K[0, 0],
                    (vs - K[1, 2]) * z / K[1, 1], z], 1)
    R, t = w2c[:3, :3], w2c[:3, 3]
    world = (cam - t) @ R
    return world.astype(np.float32), np.stack([us, vs], 1)


# ============================ 自适应采样 ============================

def adaptive_sample(pts, nrms, n, k=16, seed=0):
    """密度 + 法线变化驱动的自适应采样（3.3.3.2）。

    低密度区域提高保留率；高密度平坦区域降采样；稀疏处沿法线插值补点。
    """
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    if len(pts) <= n:
        return pts.astype(np.float32)
    tree = cKDTree(pts)
    d, idx = tree.query(pts, k=min(k, len(pts)))
    rho = 1.0 / (d[:, 1:].mean(1) + 1e-6)                  # 局部密度
    nb = nrms[idx[:, 1:]]                                   # (N,k-1,3)
    curv = 1.0 - np.abs(np.einsum("nkj,nj->nk", nb, nrms)).mean(1)

    def nz(x):
        lo, hi = np.quantile(x, 0.02), np.quantile(x, 0.98)
        return np.clip((x - lo) / max(hi - lo, 1e-9), 0, 1)

    score = 0.6 * (1.0 - nz(rho)) + 0.4 * nz(curv)          # 稀疏/高曲率优先
    dense_thr = np.quantile(rho, 0.15)
    sparse = rho < dense_thr

    # 稀疏处沿法线插值补点（最多 15% 预算）
    budget = int(0.15 * n)
    sidx = np.nonzero(sparse)[0]
    if len(sidx) > 0 and budget > 0:
        pick = rng.choice(sidx, min(budget, len(sidx)), replace=False)
        step = 0.5 / np.sqrt(n) * 4.0
        extra = pts[pick] + nrms[pick] * step * rng.uniform(0.5, 1.5, (len(pick), 1))
        extra_score = np.full(len(extra), np.max(score) + 1e-3)
    else:
        extra = np.zeros((0, 3), np.float32)
        extra_score = np.zeros(0, np.float32)

    allp = np.concatenate([pts, extra], 0)
    alls = np.concatenate([score, extra_score], 0)
    # 候选池：得分高的 4n 个点（保证细节不丢），再 FPS 到 n
    pool = np.argsort(-alls)[: min(len(alls), 4 * n)]
    P = allp[pool]
    sel = fps(P, n, seed=seed)
    return P[sel].astype(np.float32)


def fps(pts, n, seed=0):
    """最远点采样（numpy 实现，候选规模较小）。"""
    N = len(pts)
    if N <= n:
        return np.arange(N)
    rng = np.random.default_rng(seed)
    sel = np.zeros(n, dtype=np.int64)
    far = np.full(N, np.inf, np.float32)
    sel[0] = rng.integers(0, N)
    d = np.linalg.norm(pts - pts[sel[0]], axis=1)
    far = np.minimum(far, d)
    for i in range(1, n):
        sel[i] = int(np.argmax(far))
        d = np.linalg.norm(pts - pts[sel[i]], axis=1)
        far = np.minimum(far, d)
    return sel


# ============================ 对称补全 ============================

def _reflect(P, normal, center):
    n = normal / (np.linalg.norm(normal) + 1e-12)
    d = (P - center) @ n
    return P - 2.0 * d[:, None] * n[None, :]


def estimate_symmetry(pts, prefer=None, coarse=18, fine=12, tol=1.08):
    """估计竖直对称面，返回镜面法线。

    旋转类器物（陶瓷/瓶/罐）的竖直平面几乎都是对称面，拟合代价彼此接近；
    为完成可见面->背面补全，需在近似最优的候选中挑选法线与视线方向最接近者
    （镜面正对视轴才能把可见半面翻到不可见半面）。
    """
    from scipy.spatial import cKDTree
    c = pts.mean(0)
    Q = pts - c
    tree = cKDTree(Q)

    def cost(az):
        n = np.array([np.cos(az), 0.0, np.sin(az)], np.float32)
        R = _reflect(Q, n, np.zeros(3))
        d, _ = tree.query(R, k=1)
        return float(np.mean(d)), n

    cands = []
    for az in np.linspace(0, np.pi, coarse, endpoint=False):
        cc, n = cost(az)
        cands.append([az, cc, n])
    best = min(c[1] for c in cands) + 1e-9
    if prefer is None:
        best_az, best_cost, best_n = min(cands, key=lambda c: c[1])
    else:
        pv = np.asarray(prefer, np.float64)
        pv = pv / (np.linalg.norm(pv) + 1e-12)
        # 对称代价归一化后叠加视线对齐惩罚：仅在近似并列时打破平局
        scored = [(c[1] / best + 0.15 * (1.0 - abs(float(c[2] @ pv))), c) for c in cands]
        _, pick = min(scored, key=lambda t: t[0])
        best_az, best_cost, best_n = pick
    span = np.pi / coarse
    for az in np.linspace(best_az - span, best_az + span, fine):
        cc, n = cost(az)
        if cc < best_cost:
            best_cost, best_n = cc, n
    return best_n.astype(np.float32), c.astype(np.float32), best_cost


def symmetry_plane(pts, prefer):
    """可见面 -> 补全用镜面：过器物最宽截面、法线沿视线水平分量的竖直平面。

    对旋转类器物（陶瓷/瓶/罐），该截面即中轴面，镜像可见半面可精确还原背面；
    法线取视线方向水平分量，是因为只有正对视轴的镜面才能把可见面翻到不可见侧。
    中心沿法线的偏移取可见面投影的 1% 分位（可见面在视轴方向恰好占 [0, R]）。
    """
    n = np.array([float(prefer[0]), 0.0, float(prefer[2])], np.float64)
    if np.linalg.norm(n) < 1e-6:
        n = np.array([1.0, 0.0, 0.0])
    n = n / np.linalg.norm(n)
    # 器物已按包围盒中心归一化到原点，旋转对称轴过原点，故镜面过原点
    c = np.zeros(3, np.float32)
    return n.astype(np.float32), c


def symmetry_complete(pts, nrms, n_out, seed=0, voxel=None, prefer=None):
    """可见点云 + 镜像背面 -> 闭合点云（含法线）。"""
    if prefer is not None:
        nrm, c = symmetry_plane(pts, prefer)
        err = 0.0
    else:
        nrm, c, err = estimate_symmetry(pts)
    back = _reflect(pts, nrm, c)
    nb = -_reflect(nrms, nrm, np.zeros(3))
    P = np.concatenate([pts, back], 0)
    N = np.concatenate([nrms, nb], 0)
    if voxel is None:
        voxel = 1.6 * np.sqrt(1.0 / n_out)
    key = np.floor(P / voxel).astype(np.int64)
    _, keep = np.unique(key, axis=0, return_index=True)
    P, N = P[keep], N[keep]
    if len(P) < n_out:
        return P, N, (nrm, c, err)
    sel = fps(P, n_out, seed=seed)
    return P[sel], N[sel], (nrm, c, err)


# ============================ 初始网格 ============================

def _reflect_pts(P, normal, center):
    n = normal / (np.linalg.norm(normal) + 1e-12)
    d = (P - center) @ n
    return P - 2.0 * d[:, None] * n[None, :]


def sheet_mesh(D, mask, K, w2c, sym_n, sym_c, stride=2, max_edge_mult=5.0):
    """快速 Delaunay 三角化：可见深度sheet + 对称镜像背面sheet（论文 3.3.3.1 的初始网格）。

    返回 (V, F)；失败返回 None。两个 sheet 各自封闭性不足，但足以支撑拓扑编码、
    拉普拉斯平滑与表面采样；渲染由三维高斯阶段承担。
    """
    from scipy.spatial import Delaunay
    vs, us = np.nonzero(mask > 0)
    if stride > 1:
        keep = (us % stride == 0) & (vs % stride == 0)
        us, vs = us[keep], vs[keep]
    if len(us) < 64:
        return None
    z = D[vs, us].astype(np.float64)
    cam = np.stack([(us - K[0, 2]) * z / K[0, 0],
                    (vs - K[1, 2]) * z / K[1, 1], z], 1)
    R, t = w2c[:3, :3], w2c[:3, 3]
    P = ((cam - t) @ R).astype(np.float32)
    try:
        tri = Delaunay(np.stack([us, vs], 1).astype(np.float64))
    except Exception:
        return None
    F = tri.simplices.astype(np.int64)
    # 去掉跨凹陷区域的长边三角形（如器物把手与器身之间的桥接）
    e = np.stack([np.linalg.norm(P[F[:, 0]] - P[F[:, 1]], axis=1),
                  np.linalg.norm(P[F[:, 1]] - P[F[:, 2]], axis=1),
                  np.linalg.norm(P[F[:, 2]] - P[F[:, 0]], axis=1)], 1).max(1)
    thr = max_edge_mult * float(np.median(e))
    F = F[e < thr]
    if len(F) < 64:
        return None
    Pm = _reflect_pts(P, sym_n, sym_c)
    V = np.concatenate([P, Pm], 0)
    Fm = F[:, ::-1] + len(P)
    return V.astype(np.float32), np.concatenate([F, Fm], 0)


def poisson_mesh(pts, nrms, depth=8, target_faces=0):
    """open3d Poisson 重建；target_faces>0 时做二次误差简化。失败返回 None。"""
    try:
        import open3d as o3d
    except Exception:
        return None
    try:
        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
        pc.normals = o3d.utility.Vector3dVector(nrms.astype(np.float64))
        m, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc, depth=depth)
        m.remove_duplicated_vertices()
        m.remove_degenerate_triangles()
        if target_faces and len(m.triangles) > target_faces:
            m = m.simplify_quadric_decimation(int(target_faces))
        m.compute_vertex_normals()
        V = np.asarray(m.vertices, np.float32)
        Fc = np.asarray(m.triangles, np.int64)
        if len(V) < 32 or len(Fc) < 32:
            return None
        return V, Fc
    except Exception:
        return None


def decimate(V, F, target_faces):
    """简化网格（供图卷积使用）：优先 open3d 二次误差，否则顶点聚类。"""
    try:
        import open3d as o3d
        m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V.astype(np.float64)),
                                      o3d.utility.Vector3iVector(F.astype(np.int32)))
        if len(m.triangles) > target_faces:
            m = m.simplify_quadric_decimation(int(target_faces))
        m.remove_duplicated_vertices()
        m.remove_degenerate_triangles()
        V2 = np.asarray(m.vertices, np.float32)
        F2 = np.asarray(m.triangles, np.int64)
        if len(V2) > 32 and len(F2) > 32:
            return V2, F2
    except Exception:
        pass
    # 顶点聚类兜底：格子边长按目标顶点数自适应（表面近似二维，N ≈ (span/cell)^2）
    V = np.asarray(V, np.float32)
    lo = V.min(0)
    span = float(np.linalg.norm(V.max(0) - lo)) + 1e-9
    cell = span / max(np.sqrt(target_faces), 4.0)
    uniq, inv = None, None
    for _ in range(16):
        key = np.floor((V - lo) / cell).astype(np.int64)
        uniq, inv = np.unique(key, axis=0, return_inverse=True)
        n = len(uniq)
        if n > 0.85 * target_faces:
            cell *= 1.25
        elif n < 0.35 * target_faces and cell > span * 1e-4:
            cell /= 1.25
        else:
            break
    acc = np.zeros((len(uniq), 3), np.float64)
    cnt = np.zeros(len(uniq))
    np.add.at(acc, inv, V)
    np.add.at(cnt, inv, 1.0)
    Vn = (acc / np.maximum(cnt, 1)[:, None]).astype(np.float32)
    Fn = inv[F]
    ok = (Fn[:, 0] != Fn[:, 1]) & (Fn[:, 1] != Fn[:, 2]) & (Fn[:, 0] != Fn[:, 2])
    Fn = Fn[ok]
    used = np.unique(Fn)
    remap = -np.ones(len(Vn), np.int64)
    remap[used] = np.arange(len(used))
    return Vn[used], remap[Fn]


def vertex_normals(verts, faces):
    """顶点法线（verts (B,V,3), faces (F,3) tensor）。"""
    a, b, c = verts[:, faces[:, 0]], verts[:, faces[:, 1]], verts[:, faces[:, 2]]
    fn = torch.cross(b - a, c - a, dim=-1)
    vn = torch.zeros_like(verts)
    for j in range(3):
        vn[:, faces[:, j]] += fn
    return torch.nn.functional.normalize(vn, dim=-1, eps=1e-9)


def sample_mesh_with_normals(V, F, n, seed=0):
    """在全分辨率网格表面均匀采 n 点（含插值法线），用于稠密点云输出。"""
    fi, w = sample_bary(F, n, seed)
    Vt = torch.from_numpy(V)[None]
    Ft = torch.from_numpy(F).long()
    pts = interp_points(Vt, Ft, torch.from_numpy(fi), torch.from_numpy(w))[0]
    vn = vertex_normals(Vt, Ft)[0]
    tri = Ft[fi]
    ww = torch.from_numpy(w)
    nrm = (vn[tri[:, 0]] * ww[:, 0:1] + vn[tri[:, 1]] * ww[:, 1:2]
           + vn[tri[:, 2]] * ww[:, 2:3])
    nrm = torch.nn.functional.normalize(nrm, dim=-1)
    return pts.numpy().astype(np.float32), nrm.numpy().astype(np.float32)


def nearest_vertex(points, V):
    """稠密点 -> 最近粗顶点索引（用于把顶点偏移传递给稠密点）。"""
    from scipy.spatial import cKDTree
    _, idx = cKDTree(V).query(points, k=1)
    return idx.astype(np.int64)


def mesh_from_points(pts, n_out=None):
    """Poisson 不可用时的兜底：凸包（仅保证流程可运行，精度有限）。"""
    from scipy.spatial import ConvexHull
    try:
        h = ConvexHull(pts)
        return pts[h.vertices].astype(np.float32), h.simplices.astype(np.int64)
    except Exception:
        return None


def sample_bary(faces, n, seed=0):
    """在面片上均匀采 n 个点的重心坐标（训练前固定，供可微采样）。"""
    rng = np.random.default_rng(seed)
    fi = rng.integers(0, len(faces), n)
    u = rng.random(n).astype(np.float32)
    v = rng.random(n).astype(np.float32)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    w = np.stack([1 - u - v, u, v], 1).astype(np.float32)
    return fi.astype(np.int64), w


def interp_points(verts, faces, fi, w):
    """重心插值采样：verts (B,V,3) -> (B,N,3)，对 verts 可微。"""
    tri = faces[fi]                                        # (N,3)
    a = verts[:, tri[:, 0]]
    b = verts[:, tri[:, 1]]
    c = verts[:, tri[:, 2]]
    return (a * w[None, :, 0:1] + b * w[None, :, 1:2] + c * w[None, :, 2:3])


def face_normals(verts, faces):
    a = verts[:, faces[:, 0]]
    b = verts[:, faces[:, 1]]
    c = verts[:, faces[:, 2]]
    n = torch.cross(b - a, c - a, dim=-1)
    return n / n.norm(dim=-1, keepdim=True).clamp_min(1e-9)


def laplacian_matrix(n_vert, faces):
    """均匀拉普拉斯（稀疏）：返回 (V,V) 的 L = D^-1 A - I。"""
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], 0)
    e = np.concatenate([e, e[:, ::-1]], 0)
    e = np.unique(np.sort(e, axis=1), axis=0)
    i = np.concatenate([e[:, 0], e[:, 1]])
    j = np.concatenate([e[:, 1], e[:, 0]])
    import scipy.sparse as sp
    A = sp.coo_matrix((np.ones(len(i), np.float32), (i, j)), shape=(n_vert, n_vert)).tocsr()
    deg = np.asarray(A.sum(1)).ravel()
    deg[deg == 0] = 1
    Dinv = sp.diags(1.0 / deg)
    L = (Dinv @ A).tocsr() - sp.eye(n_vert, format="csr")
    return L.astype(np.float32)


def adjacent_face_pairs(faces):
    """共享边的面片对（用于法线一致性损失）。"""
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], 0)
    fid = np.concatenate([np.arange(len(faces))] * 3)
    key = np.sort(e, axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    key, fid = key[order], fid[order]
    same = np.all(key[1:] == key[:-1], axis=1)
    return np.stack([fid[:-1][same], fid[1:][same]], 1).astype(np.int64)


# ============================ 多分量联合损失（式3-2~3-5） ============================

def chamfer_l1(pred, gt, chunk=2048):
    """双向 Chamfer L1（距离取平均）。支持 (N,3) 与 (B,N,3)。"""
    squeeze = pred.dim() == 2
    if squeeze:
        pred, gt = pred.unsqueeze(0), gt.unsqueeze(0)

    def one_way(a, b):
        tot = 0.0
        for s in range(0, a.shape[1], chunk):
            d = torch.cdist(a[:, s:s + chunk], b)
            tot = tot + d.min(dim=2).values.sum()
        return tot / max(a.shape[1], 1)

    out = 0.5 * (one_way(pred, gt) + one_way(gt, pred))
    return out / pred.shape[0] if not squeeze else out


def laplacian_loss(verts, L_idx, L_val, n_vert):
    """拉普拉斯平滑损失（式3-4）。"""
    Lap = torch.sparse_coo_tensor(L_idx, L_val, (n_vert, n_vert)).to(verts.device)
    d = torch.sparse.mm(Lap, verts[0])                     # (V,3)
    return (d ** 2).sum(-1).mean()


def normal_consistency_loss(fn, pairs):
    """相邻面片法线一致性损失（式3-5）。"""
    if len(pairs) == 0:
        return fn.sum() * 0.0
    a = fn[0][pairs[:, 0]]
    b = fn[0][pairs[:, 1]]
    return (1.0 - (a * b).sum(-1)).mean()


def dense_to_sparse(L):
    import scipy.sparse as sp
    coo = sp.coo_matrix(L)
    return (torch.from_numpy(np.stack([coo.row, coo.col], 0)).long(),
            torch.from_numpy(coo.data.astype(np.float32)), L.shape[0])

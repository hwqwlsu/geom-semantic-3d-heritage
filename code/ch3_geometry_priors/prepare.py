# -*- coding: utf-8 -*-
"""阶段一预处理：几何先验 -> 深度—法线联合优化 -> 反投影/采样/对称补全/初始网格

两段式（ZoeDepth 只跑一次）：
  python -m ch3.prepare --stage priors [--limit N]
  python -m ch3.prepare --stage geom --joint 1
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from . import config as C
from . import geometry as G
from . import priors as P
from .camera import fit_distance


def cam_dist(w2c=None):
    """相机距离：优先由 w2c 反解（渲染时按投影范围自适应，逐样本不同）。"""
    if w2c is not None:
        R, t = w2c[:3, :3], w2c[:3, 3]
        return float(np.linalg.norm(-R.T @ t))
    return fit_distance(C.TARGET_RADIUS * np.sqrt(3), C.FOV_Y, C.FILL)


def load_manifest(root):
    with open(os.path.join(root, "manifest.json"), encoding="utf-8") as f:
        return json.load(f)["samples"]


def stage_priors(root, limit=0, device="cuda"):
    samples = load_manifest(root)
    if limit:
        samples = samples[:limit]
    out_dir = os.path.join(root, "priors")
    os.makedirs(out_dir, exist_ok=True)
    dp = P.DepthPrior(device=device)
    nn_path = os.path.join(root, "normal_net.pt")
    net = None
    if os.path.exists(nn_path):
        net = P.NormalNet().to(device).eval()
        net.load_state_dict(torch.load(nn_path, map_location=device))
    else:
        print("[warn] normal_net.pt 不存在，法线暂用深度差分代替（先跑 train_normal）")
    t0 = time.time()
    for i, s in enumerate(samples):
        dst = os.path.join(out_dir, s["file"].replace(".npz", ".npz"))
        if os.path.exists(dst):
            continue
        z = np.load(os.path.join(root, "cache", s["file"]))
        rgb = z["rgb"]
        mask = P.foreground_mask(rgb)
        K = z["K"]
        dist = cam_dist(z["w2c"])
        d = dp.predict(rgb)
        d = P.align_depth_to_object(d, torch.from_numpy(mask.astype(np.float32)).to(device),
                                    dist)
        d = d.detach().cpu().numpy().astype(np.float32)
        d = d * (mask > 0)
        if net is not None:
            with torch.no_grad():
                x = torch.from_numpy(rgb).float().to(device).permute(2, 0, 1)[None] / 255.0
                x = torch.nn.functional.interpolate(x, size=(C.IMG, C.IMG), mode="bilinear",
                                                    align_corners=False)
                n = net(x)[0].permute(1, 2, 0).cpu().numpy().astype(np.float32)
        else:
            n = P.normals_from_depth_np(d, K, mask)
        np.savez_compressed(dst, depth=d, normal=n, mask=mask)
        if (i + 1) % 20 == 0:
            print("[priors] %d/%d  %.1f s/样本" % (i + 1, len(samples), (time.time() - t0) / (i + 1)),
                  flush=True)
    print("priors done %.1f min" % ((time.time() - t0) / 60))


def stage_geom(root, joint=True, limit=0, device="cuda", tag=None, use_bnd=True):
    samples = load_manifest(root)
    if limit:
        samples = samples[:limit]
    tag = tag or ("joint" if joint else "nojoint")
    out_dir = os.path.join(root, "pre", tag)
    os.makedirs(out_dir, exist_ok=True)
    dist = cam_dist()
    t0 = time.time()
    for i, s in enumerate(samples):
        dst = os.path.join(out_dir, s["file"])
        if os.path.exists(dst):
            continue
        z = np.load(os.path.join(root, "cache", s["file"]))
        pz = np.load(os.path.join(root, "priors", s["file"]))
        rgb, K, w2c = z["rgb"], z["K"], z["w2c"]
        mask = pz["mask"] if "mask" in pz else z["mask"]
        D0, N0 = pz["depth"], pz["normal"]
        tg = time.time()
        if joint:
            B = P.boundary_map(rgb, D0, mask)
            D, N = P.refine_depth_normal(D0, N0, rgb, mask, B, K, device=device,
                                         use_boundary=use_bnd)
        else:
            D, N = D0, N0
        t_joint = time.time() - tg

        tg = time.time()
        pts, pix = G.backproject(D, mask, K, w2c)
        if len(pts) < 256:
            print("skip (too few points)", s["uid"]); continue
        nrm = N[pix[:, 1], pix[:, 0]]
        if len(pts) > C.N_VIS:
            sel = np.random.default_rng(0).choice(len(pts), C.N_VIS, replace=False)
            pts, nrm = pts[sel], nrm[sel]
        pin = G.adaptive_sample(pts, nrm, C.N_IN, seed=0)
        # 计算输入点的法线（最近邻）
        from scipy.spatial import cKDTree
        _, idx = cKDTree(pts).query(pin, k=1)
        nin = nrm[idx]
        Rw, tw = w2c[:3, :3], w2c[:3, 3]
        eye = (-Rw.T @ tw).astype(np.float32)
        pfull, nfull, sym = G.symmetry_complete(pts, nrm, C.N_GT, seed=0, prefer=eye)
        mesh = G.sheet_mesh(D, mask, K, w2c, sym[0], sym[1], stride=1)
        if mesh is None:
            mesh = G.poisson_mesh(pfull, nfull) or G.mesh_from_points(pfull)
        if mesh is None:
            print("skip (no mesh)", s["uid"]); continue
        Vd, Fd = mesh
        # 稠密输出点（全分辨率网格表面）与粗网格（图卷积）
        pdense, ndense = G.sample_mesh_with_normals(Vd, Fd, C.N_GT, seed=0)
        Vc, Fc = G.decimate(Vd, Fd, C.N_COARSE_FACES)
        vidx = G.nearest_vertex(pdense, Vc)
        from .model import build_features, vertex_curvature
        curvature = vertex_curvature(torch.from_numpy(Vc)[None], Fc)
        with torch.no_grad():
            pfeat, vfeat = build_features(torch.from_numpy(pin), torch.from_numpy(nin),
                                          torch.from_numpy(Vc), Fc, curvature)
        t_geo = time.time() - tg
        np.savez_compressed(
            dst, rgb=rgb, mask=mask, K=K, w2c=w2c,
            depth=D, normal=N, depth0=D0, normal0=N0,
            pts=pts.astype(np.float32), nrm=nrm.astype(np.float32),
            pin=pin.astype(np.float32), nin=nin.astype(np.float32),
            pfull=pfull.astype(np.float32), nfull=nfull.astype(np.float32),
            pdense=pdense, ndense=ndense, vidx=vidx,
            V=Vc.astype(np.float32), F=Fc.astype(np.int64),
            curv=curvature.numpy().astype(np.float32),
            pfeat=pfeat[0].numpy().astype(np.float32),
            vfeat=vfeat[0].numpy().astype(np.float32),
            gt_pts=z["gt_pts"], gt_normals=z["gt_normals"],
            sym_n=sym[0], split=s["split"], uid=s["uid"], view=s["view"],
            t_joint=t_joint, t_geo=t_geo)
        if (i + 1) % 20 == 0:
            print("[geom:%s] %d/%d  %.2f s/样本 (joint %.2f / geo %.2f)"
                  % (tag, i + 1, len(samples), (time.time() - t0) / (i + 1), t_joint, t_geo),
                  flush=True)
    print("geom done %.1f min" % ((time.time() - t0) / 60))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=C.DATA_ROOT)
    ap.add_argument("--stage", choices=["priors", "geom"], required=True)
    ap.add_argument("--joint", type=int, default=1)
    ap.add_argument("--tag", default="")
    ap.add_argument("--nobnd", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    C.ensure_dirs()
    if a.stage == "priors":
        stage_priors(a.root, a.limit, a.device)
    else:
        stage_geom(a.root, bool(a.joint), a.limit, a.device,
                   tag=(a.tag or None), use_bnd=not bool(a.nobnd))


if __name__ == "__main__":
    main()

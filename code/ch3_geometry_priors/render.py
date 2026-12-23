# -*- coding: utf-8 -*-
"""数据集构建：glb -> (RGB 224, 深度, 法线, 掩膜, GT 点云)

每个模型渲染 VIEW_AZIM_DEG 中的若干视角；按模型划分 train/val/test（7:1.5:1.5）。
深度为相机 z（物体坐标单位），法线为相机系单位法线，均由 GT 网格光栅化得到。

用法（服务器，无头 EGL）：
  PYOPENGL_PLATFORM=egl python -m ch3.render --glb_dir /root/autodl-tmp/ceramic_glbs \
      --out ch3_data --workers 8
"""
import argparse
import json
import os
import traceback
import zlib

import numpy as np

from . import config as C
from .camera import (normalize_mesh_vertices, look_at_cv, cv_to_gl_pose,
                     orbit_eye, fit_distance)


# ----------------------------- 划分 -----------------------------

def build_split(uids, seed=0):
    uids = sorted(set(uids))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(uids))
    n = len(uids)
    n_tr = int(round(C.SPLIT_RATIO[0] * n))
    n_va = int(round(C.SPLIT_RATIO[1] * n))
    split = {}
    for rank, idx in enumerate(order):
        u = uids[idx]
        split[u] = "train" if rank < n_tr else ("val" if rank < n_tr + n_va else "test")
    return split


def list_glbs(glb_dir):
    """收集可渲染网格：.glb（Objaverse）或 .obj（ShapeNet 等）。"""
    out = {}
    for dirpath, _, files in os.walk(glb_dir):
        for fn in files:
            if fn.endswith(".glb") or fn.endswith(".obj"):
                out[os.path.splitext(fn)[0]] = os.path.join(dirpath, fn)
    return out


# ----------------------------- 几何工具 -----------------------------

def load_mesh(glb_path):
    """加载 glb 并合并为单一 Trimesh。

    纹理/材质合并（dump/concatenate 携带 TextureVisuals）在带大图集的 glb 上极慢，
    本章渲染只需几何与统一材质着色，故先剥离视觉信息再合并。
    另：Objaverse 里多部件器物常有 70+ 个 primitive，trimesh.util.concatenate 在这种
    情况下会退化到分钟级（内部反复 merge_vertices / 顶点法线），因此改为按节点变换
    手动做 numpy 级拼接（顶点平移 + 面索引偏移）。
    """
    import trimesh
    try:
        m = trimesh.load(glb_path, force="scene", skip_materials=True)
    except TypeError:
        m = trimesh.load(glb_path, force="scene")
    if isinstance(m, trimesh.Scene):
        geoms = list(m.geometry.values())
        if not geoms:
            return None
        if len(geoms) == 1:
            m = geoms[0]
        else:
            m = concat_scene_arrays(m, trimesh, geoms)
    if not isinstance(m, trimesh.Trimesh) or len(m.faces) == 0:
        return None
    if len(m.faces) > 3_000_000:
        return None
    m.remove_unreferenced_vertices()
    return m


def concat_scene_arrays(scene, trimesh, geoms):
    """按场景图节点变换把多个 geometry 拼成单个 Trimesh（纯 numpy，毫秒级）。"""
    vs, fs = [], []
    off = 0
    try:
        nodes = list(scene.graph.nodes_geometry)
    except Exception:
        nodes = []
    if nodes:
        for node in nodes:
            T, gname = scene.graph[node]
            g = scene.geometry[gname]
            v = np.asarray(g.vertices, np.float64)
            if T is not None:
                v = trimesh.transformations.transform_points(v, np.asarray(T, np.float64))
            f = np.asarray(g.faces, np.int64)
            if len(f) == 0:
                continue
            vs.append(v)
            fs.append(f + off)
            off += len(v)
    if not vs:
        vs = [np.asarray(g.vertices, np.float64) for g in geoms]
        off = 0
        for g in geoms:
            f = np.asarray(g.faces, np.int64)
            fs.append(f + off)
            off += len(g.vertices)
    V = np.concatenate(vs, 0).astype(np.float32)
    F = np.concatenate(fs, 0).astype(np.int64)
    return trimesh.Trimesh(vertices=V, faces=F, process=False)


def sample_surface_with_normals(mesh, n, rng):
    """面片面积加权采样（numpy 直算）。

    trimesh.sample_surface 在 60 万面级网格上单次耗时可达 160 s（内部反复重建
    三角形缓存），是本阶段的实际瓶颈；此处直接按面面积逆 CDF 采样，
    同分布但快两个数量级。
    """
    v = np.asarray(mesh.vertices, np.float64)
    f = np.asarray(mesh.faces, np.int64)
    tri = v[f]                                   # (F, 3, 3)
    e1 = tri[:, 1] - tri[:, 0]
    e2 = tri[:, 2] - tri[:, 0]
    cross = np.cross(e1, e2)
    area = 0.5 * np.linalg.norm(cross, axis=1)
    keep = area > 0
    if not keep.any():
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32)
    cdf = np.cumsum(area[keep])
    total = cdf[-1]
    sel = np.flatnonzero(keep)
    idx = sel[np.searchsorted(cdf, rng.random(n) * total)]
    r1 = np.sqrt(rng.random(n))
    r2 = rng.random(n)
    a = ((1 - r1)[:, None] * tri[idx, 0] + (r1 * (1 - r2))[:, None] * tri[idx, 1]
         + (r1 * r2)[:, None] * tri[idx, 2])
    fn = cross[idx] / np.maximum(np.linalg.norm(cross[idx], axis=1, keepdims=True), 1e-12)
    return a.astype(np.float32), fn.astype(np.float32)


def depth_to_normal(depth, mask, K):
    """深度图 -> 相机系法线（有限差分），不连续处掩膜为 0。"""
    H, W = depth.shape
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    us, vs = np.meshgrid(np.arange(W), np.arange(H))
    x = (us - cx) * depth / fx
    y = (vs - cy) * depth / fy
    P = np.stack([x, y, depth], axis=-1)
    n = np.zeros_like(P)
    # 中心差分（边界用单侧）
    du = np.zeros_like(P)
    dv = np.zeros_like(P)
    du[:, 1:-1] = P[:, 2:] - P[:, :-2]
    du[:, 0] = P[:, 1] - P[:, 0]
    du[:, -1] = P[:, -1] - P[:, -2]
    dv[1:-1, :] = P[2:, :] - P[:-2, :]
    dv[0, :] = P[1, :] - P[0, :]
    dv[-1, :] = P[-1, :] - P[-2, :]
    nrm = np.cross(du, dv)
    ln = np.linalg.norm(nrm, axis=-1, keepdims=True)
    nrm = nrm / np.maximum(ln, 1e-12)
    # 朝向相机（相机看向 +z，法线 z 分量应为负）
    flip = nrm[..., 2] > 0
    nrm[flip] *= -1
    # 深度不连续处丢弃
    gx = np.abs(du[..., 2])
    gy = np.abs(dv[..., 2])
    edge = (gx > 0.04) | (gy > 0.04)
    ok = mask & (~edge) & (ln[..., 0] > 1e-9)
    return nrm.astype(np.float32), ok.astype(np.uint8)


# ----------------------------- 单模型渲染 -----------------------------

def _render_one(uid, glb_path, split, views, cache_dir):
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    import pyrender
    import trimesh  # noqa: F401

    rng = np.random.default_rng(zlib.crc32(uid.encode()))
    names = ["%s_v%d.npz" % (uid, vi) for vi in range(len(views))]
    if all(os.path.exists(os.path.join(cache_dir, n)) for n in names):
        return uid, "ok", []
    with open(os.path.join(cache_dir, "_progress.log"), "a", encoding="utf-8") as pf:
        pf.write("%s\n" % uid)
    try:
        mesh = load_mesh(glb_path)
        if mesh is None:
            return uid, "fail", "bad mesh"
        v, M = normalize_mesh_vertices(mesh.vertices, C.TARGET_RADIUS)
        mesh = trimesh.Trimesh(vertices=v, faces=mesh.faces, process=False)
        mesh.remove_unreferenced_vertices()
        if len(mesh.faces) == 0:
            return uid, "fail", "empty after normalize"

        gt_pts, gt_nrm = sample_surface_with_normals(mesh, C.N_GT, rng)

        obj_r = float(np.linalg.norm(v, axis=1).max())
        dist = fit_distance(obj_r, C.FOV_Y, C.FILL)
        foc = 0.5 * C.IMG / np.tan(C.FOV_Y / 2)
        # 按实际投影范围校正距离（细长器物的包围球远大于其轮廓，需二次拟合）
        for _ in range(3):
            eye0 = orbit_eye(np.deg2rad(views[0]), np.deg2rad(C.ELEV_DEG), dist)
            w0 = look_at_cv(eye0, np.zeros(3))
            cam0 = v @ w0[:3, :3].T + w0[:3, 3]
            uu = foc * cam0[:, 0] / cam0[:, 2] + C.IMG / 2
            vv = foc * cam0[:, 1] / cam0[:, 2] + C.IMG / 2
            ext = max(np.abs(uu - C.IMG / 2).max(), np.abs(vv - C.IMG / 2).max()) / C.IMG
            if ext < 1e-6:
                break
            dist = float(np.clip(dist * ext / (C.FILL * 0.5), obj_r * 1.05, obj_r * 20))
        K = np.array([[foc, 0, C.IMG / 2], [0, foc, C.IMG / 2], [0, 0, 1]], np.float32)

        pr_mesh = pyrender.Mesh.from_trimesh(mesh, smooth=True)
        out = []
        for vi, az in enumerate(views):
            eye = orbit_eye(np.deg2rad(az), np.deg2rad(C.ELEV_DEG), dist)
            w2c = look_at_cv(eye, np.zeros(3))
            gl = cv_to_gl_pose(w2c)
            scene = pyrender.Scene(bg_color=[255, 255, 255, 0], ambient_light=[0.55, 0.55, 0.55])
            scene.add(pr_mesh)
            cam = pyrender.PerspectiveCamera(yfov=2 * np.arctan(C.IMG / (2 * foc)),
                                             aspectRatio=1.0,
                                             znear=0.01, zfar=dist * 4)
            scene.add(cam, pose=gl)
            for li, lpos in enumerate([eye, eye + np.array([0.6, -0.5, 0.4])]):
                light = pyrender.DirectionalLight(np.ones(3), 3.5 if li == 0 else 1.8)
                lp = np.eye(4)
                lp[:3, 3] = lpos
                scene.add(light, pose=lp)
            r = pyrender.OffscreenRenderer(C.IMG, C.IMG)
            color, depth = r.render(scene)
            r.delete()
            mask = (depth > 0).astype(np.uint8)
            nrm, nok = depth_to_normal(depth.astype(np.float32), mask.astype(bool), K)
            name = "%s_v%d.npz" % (uid, vi)
            np.savez_compressed(
                os.path.join(cache_dir, name),
                rgb=color[..., :3].astype(np.uint8),
                depth=depth.astype(np.float32), normal=nrm, nmask=nok,
                mask=mask, K=K, w2c=w2c.astype(np.float32),
                gt_pts=gt_pts, gt_normals=gt_nrm,
            )
            out.append({"uid": uid, "view": vi, "azim": az, "split": split,
                        "file": name, "n_visible": int(mask.sum())})
        return uid, "ok", out
    except Exception:
        return uid, "fail", traceback.format_exc(limit=3)


def render_model(args_bundle):
    """带超时保护的单模型渲染（个别 glb 的几何异常会长时间挂起）。"""
    import signal

    def _hand(signum, frame):
        raise TimeoutError("model timeout")

    old = signal.signal(signal.SIGALRM, _hand)
    signal.setitimer(signal.ITIMER_REAL, float(os.environ.get("CH3_MODEL_TIMEOUT", 180)))
    try:
        return _render_one(*args_bundle)
    except TimeoutError:
        return args_bundle[0], "fail", "timeout"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def _entry(bundle):
    return render_model(bundle)


def build_manifest(out):
    """由 cache 目录与固定划分重建 manifest（分片渲染后调用）。"""
    uids = sorted({os.path.basename(p).split("_v")[0]
                   for p in os.listdir(os.path.join(out, "cache")) if p.endswith(".npz")})
    split = build_split(uids)
    samples = []
    for fn in sorted(os.listdir(os.path.join(out, "cache"))):
        if not fn.endswith(".npz"):
            continue
        uid = fn.split("_v")[0]
        vi = int(fn.split("_v")[1].split(".")[0])
        samples.append({"uid": uid, "view": vi, "azim": C.VIEW_AZIM_DEG[vi],
                        "split": split[uid], "file": fn})
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"samples": samples, "n_glb": len(uids), "img": C.IMG,
                   "views": C.VIEW_AZIM_DEG}, f, ensure_ascii=False, indent=1)
    n = {"train": 0, "val": 0, "test": 0}
    for s in samples:
        n[s["split"]] += 1
    print("manifest: %d 样本  %s" % (len(samples), n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glb_dir", default=C.GLB_DIR)
    ap.add_argument("--out", default=C.DATA_ROOT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--build_manifest", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--gl_platform", default="egl")
    args = ap.parse_args()
    os.environ.setdefault("PYOPENGL_PLATFORM", args.gl_platform)

    cache = os.path.join(args.out, "cache")
    os.makedirs(cache, exist_ok=True)
    if args.build_manifest:
        build_manifest(args.out)
        return
    glbs = list_glbs(args.glb_dir)
    print("found %d glb" % len(glbs), flush=True)
    split = build_split(list(glbs))
    uids = sorted(glbs)[args.offset::args.stride]
    if args.only:
        uids = [args.only] if args.only in glbs else []
    if args.limit:
        uids = uids[:args.limit]
    bundles = [(u, glbs[u], split[u], C.VIEW_AZIM_DEG, cache) for u in uids]

    import multiprocessing as mp
    if args.workers > 1:
        ctx = mp.get_context("spawn")
        with ctx.Pool(args.workers) as pool:
            res = pool.map(_entry, bundles, chunksize=1)
    else:
        res = [_entry(b) for b in bundles]

    man, bad = [], []
    for uid, st, msg in res:
        if st == "ok":
            man += msg
        else:
            bad.append((uid, msg))
    if args.stride == 1 and args.offset == 0:
        with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump({"samples": man, "n_glb": len(glbs), "img": C.IMG,
                       "views": C.VIEW_AZIM_DEG}, f, ensure_ascii=False, indent=1)
    print("ok samples=%d fail=%d" % (len(man), len(bad)), flush=True)
    for u, m in bad[:10]:
        print("FAIL", u, m)


if __name__ == "__main__":
    main()

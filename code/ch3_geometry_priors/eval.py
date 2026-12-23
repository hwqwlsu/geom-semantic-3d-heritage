# -*- coding: utf-8 -*-
"""单配置评测：对测试划分逐样本输出 CD-L1 / F-score / NC / 各阶段耗时

用法：
  python -m ch3.eval --config geom --seed 0
  python -m ch3.eval --config gauss --seed 0
  python -m ch3.eval --config no_dual --seed 0
  python -m ch3.eval --baseline pix2vox --seed 0
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import config as C
from . import geometry as G
from .baselines import build as build_base
from .gauss import init_gaussians, optimize_gaussians
from .metrics import all_metrics, estimate_normals
from .model import DualBranch

CONFIGS = {
    # 名称: (dual 变体, 是否高斯优化)
    "geom": ("full", False),
    "gauss": ("full", True),
    "no_dual": ("no_dual", False),
    "no_multi_loss": ("no_multi_loss", False),
    "no_joint": ("no_joint", False),
}


def load_manifest(root):
    with open(os.path.join(root, "manifest.json"), encoding="utf-8") as f:
        return json.load(f)["samples"]


def point_colors(pts, rgb, K, w2c):
    """把点投影到输入图像取颜色（用于高斯颜色初始化）。"""
    R, t = w2c[:3, :3], w2c[:3, 3]
    cam = pts @ R.T + t
    z = np.maximum(cam[:, 2], 1e-6)
    u = (K[0, 0] * cam[:, 0] / z + K[0, 2]).round().astype(int)
    v = (K[1, 1] * cam[:, 1] / z + K[1, 2]).round().astype(int)
    H, W = rgb.shape[:2]
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    col = np.tile(np.array([[0.6, 0.55, 0.5]], np.float32), (len(pts), 1))
    col[ok] = rgb[v[ok], u[ok]].astype(np.float32) / 255.0
    return col


@torch.no_grad()
def forward_dual(net, item, device):
    pfeat = torch.from_numpy(item["pfeat"]).float().to(device)[None]
    vfeat = torch.from_numpy(item["vfeat"]).float().to(device)[None]
    verts = torch.from_numpy(item["V"]).float().to(device)[None]
    faces = torch.from_numpy(item["F"]).long().to(device)
    pdense = torch.from_numpy(item["pdense"]).float().to(device)
    vidx = torch.from_numpy(item["vidx"]).long().to(device)
    out = net(pfeat, vfeat, verts, faces, pdense, vidx)
    return out["pts"][0].cpu().numpy().astype(np.float32)


def eval_config(root, config, seed, split="test", device="cuda", limit=0, gauss_iters=None,
                tag="", pre_tag="", out_tag="", n_gauss=0):
    variant, use_gauss = CONFIGS[config]
    joint = variant != "no_joint"
    tag_pre = pre_tag or ("joint" if joint else "nojoint")
    ck = os.path.join(root, "runs", "dual_%s%s_s%d.pt" % (variant, tag, seed))
    if not os.path.exists(ck):
        raise SystemExit("缺少权重 %s" % ck)
    net = DualBranch(use_mesh=(variant != "no_dual")).to(device)
    net.load_state_dict(torch.load(ck, map_location=device))
    net.eval()

    samples = [s for s in load_manifest(root) if s["split"] == split]
    if limit:
        samples = samples[:limit]
    recs = []
    for i, s in enumerate(samples):
        p = os.path.join(root, "pre", tag_pre, s["file"])
        if not os.path.exists(p):
            continue
        item = dict(np.load(p))
        t0 = time.time()
        pts = forward_dual(net, item, device)
        t_net = time.time() - t0
        t_joint = float(item.get("t_joint", 0.0))
        t_geo = float(item.get("t_geo", 0.0))
        pred_n = estimate_normals(pts)
        t_gauss = 0.0
        nd_use = item["ndense"]
        if use_gauss:
            tg = time.time()
            if n_gauss and len(pts) > n_gauss:
                sel = np.random.default_rng(seed).choice(len(pts), n_gauss, replace=False)
                sel.sort()
                pts = pts[sel]
                pred_n = pred_n[sel]
                nd_use = nd_use[sel]
            col = point_colors(pts, item["rgb"], item["K"], item["w2c"])
            gm = init_gaussians(pts, nd_use, col,
                                curv=None, scale_mul=1.0).to(device)
            gp, gn, _ = optimize_gaussians(
                gm, item["rgb"], item["depth"], item["normal"], item["mask"],
                item["K"], item["w2c"], C.IMG, C.IMG,
                iters=gauss_iters or C.GAUSS_ITERS, lr=C.GAUSS_LR)
            t_gauss = time.time() - tg
            pts = gp
            pred_n = gn
        m = all_metrics(pts, pred_n, item["gt_pts"], item["gt_normals"], C.F_SCORE_TAU)
        recs.append({"uid": str(item["uid"]), "view": int(item["view"]),
                     "split": split, "cd_l1": m["cd_l1"], "cd_l2": m["cd_l2"],
                     "f_score": m["f_score"], "f01": m["f01"], "f03": m["f03"],
                     "f05": m["f05"], "nc": m["nc"], "t_net": t_net, "t_joint": t_joint,
                     "t_geo": t_geo, "t_gauss": t_gauss,
                     "t_total": t_net + t_joint + t_geo + t_gauss})
        if (i + 1) % 10 == 0:
            print("  %d/%d  CD %.4f  F %.3f  NC %.3f"
                  % (i + 1, len(samples), np.mean([r["cd_l1"] for r in recs]),
                     np.mean([r["f_score"] for r in recs]), np.mean([r["nc"] for r in recs])),
                  flush=True)
    out_dir = os.path.join(root, "results", "%s%s%s_s%d" % (config, tag, out_tag, seed))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(recs, f, ensure_ascii=False, indent=1)
    print("[%s s%d] n=%d CD %.2f(x1e-4) F %.3f NC %.3f t %.2fs"
          % (config, seed, len(recs), np.mean([r["cd_l1"] for r in recs]) * 1e4,
             np.mean([r["f_score"] for r in recs]), np.mean([r["nc"] for r in recs]),
             np.mean([r["t_total"] for r in recs])))
    return recs


def eval_baseline(root, model_name, seed, split="test", device="cuda", limit=0):
    ck = os.path.join(root, "runs", "base_%s_s%d.pt" % (model_name, seed))
    if not os.path.exists(ck):
        raise SystemExit("缺少权重 %s" % ck)
    net = build_base(model_name).to(device)
    net.load_state_dict(torch.load(ck, map_location=device))
    net.eval()
    samples = [s for s in load_manifest(root) if s["split"] == split]
    if limit:
        samples = samples[:limit]
    recs = []
    with torch.no_grad():
        for i, s in enumerate(samples):
            p = os.path.join(root, "pre", "joint", s["file"])
            if not os.path.exists(p):
                continue
            item = dict(np.load(p))
            x = torch.from_numpy(item["rgb"]).float().to(device).permute(2, 0, 1)[None] / 255.0
            t0 = time.time()
            pts = net(x)[0].cpu().numpy()
            t = time.time() - t0
            pn = estimate_normals(pts)
            m = all_metrics(pts, pn, item["gt_pts"], item["gt_normals"], C.F_SCORE_TAU)
            recs.append({"uid": str(item["uid"]), "view": int(item["view"]), "split": split,
                         "cd_l1": m["cd_l1"], "cd_l2": m["cd_l2"], "f_score": m["f_score"],
                         "f01": m["f01"], "f03": m["f03"], "f05": m["f05"], "nc": m["nc"],
                         "t_net": t, "t_joint": 0.0, "t_geo": 0.0, "t_gauss": 0.0, "t_total": t})
    out_dir = os.path.join(root, "results", "%s_s%d" % (model_name, seed))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(recs, f, ensure_ascii=False, indent=1)
    print("[base %s s%d] n=%d CD %.2f F %.3f NC %.3f"
          % (model_name, seed, len(recs), np.mean([r["cd_l1"] for r in recs]) * 1e4,
             np.mean([r["f_score"] for r in recs]), np.mean([r["nc"] for r in recs])))
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=C.DATA_ROOT)
    ap.add_argument("--config", default="geom")
    ap.add_argument("--baseline", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="test")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--gauss_iters", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--pre_tag", default="")
    ap.add_argument("--out_tag", default="")
    ap.add_argument("--n_gauss", type=int, default=0)
    a = ap.parse_args()
    if a.baseline:
        eval_baseline(a.root, a.baseline, a.seed, a.split, a.device, a.limit)
    else:
        eval_config(a.root, a.config, a.seed, a.split, a.device, a.limit,
                    a.gauss_iters or None, a.tag, a.pre_tag, a.out_tag, a.n_gauss)


if __name__ == "__main__":
    main()

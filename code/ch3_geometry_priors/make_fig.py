# -*- coding: utf-8 -*-
"""定性对比图：输入 | GT（新视角） | 本文几何 | 本文+高斯优化 | 基线

服务器端只产出无文字的纯图像行（PNG），中文列标题由本地脚本合成，
避免服务器缺少中文字体。用法：
  python -m ch3.make_fig --root /root/autodl-tmp/ch3_data --seed 0 --n 4
"""
import argparse
import json
import os

import numpy as np
import torch

from . import config as C
from . import gauss as GS
from .baselines import build as build_base
from .camera import fit_distance, look_at_cv, orbit_eye
from .metrics import cd_l1, estimate_normals
from .model import DualBranch


def cam_dist(w2c=None):
    """每样本真实相机距离（渲染时按投影范围自适应）。"""
    if w2c is not None:
        R, t = w2c[:3, :3], w2c[:3, 3]
        return float(np.linalg.norm(-R.T @ t))
    return fit_distance(C.TARGET_RADIUS * np.sqrt(3), C.FOV_Y, C.FILL)


def shade(nrm, eye):
    """法线着色（Lambert，双灯），转成 0-1 颜色。"""
    n = np.asarray(nrm, np.float64)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    view = np.asarray(eye, np.float64)
    view /= np.linalg.norm(view) + 1e-12
    l1 = view
    l2 = view + np.array([0.5, 0.6, -0.3])
    l2 /= np.linalg.norm(l2)
    s = 0.20 + 0.62 * np.abs(n @ l1) + 0.30 * np.abs(n @ l2)
    s = np.clip(s, 0, 1)[:, None]
    base = np.array([[0.86, 0.87, 0.90]], np.float64)
    shade_col = 1.0 - (1.0 - base) * 0.0            # 保持中性色
    col = s * base + (1 - s) * np.array([[0.18, 0.19, 0.22]], np.float64) * shade_col
    return col.astype(np.float32)


def splat_panel(pts, nrm, K, w2c, eye, scale_mul=0.55):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    col = shade(nrm, eye)
    g = GS.init_gaussians(pts, nrm, col, curv=None, scale_mul=scale_mul).to(dev)
    with torch.no_grad():
        out = GS.render_splat(g.means, g.scales, g.quats, torch.sigmoid(g.op_logit),
                              torch.as_tensor(col, device=dev),
                              torch.as_tensor(K, dtype=torch.float32, device=dev),
                              torch.as_tensor(w2c, dtype=torch.float32, device=dev),
                              C.IMG, C.IMG)
    img = out["color"].cpu().numpy()
    a = out["alpha"].cpu().numpy()[..., None]
    img = img * a + 1.0 * (1 - a)
    return np.clip(img, 0, 1)


def forward_dual(net, item, device):
    pfeat = torch.from_numpy(item["pfeat"]).float().to(device)[None]
    vfeat = torch.from_numpy(item["vfeat"]).float().to(device)[None]
    verts = torch.from_numpy(item["V"]).float().to(device)[None]
    faces = torch.from_numpy(item["F"]).long().to(device)
    pdense = torch.from_numpy(item["pdense"]).float().to(device)
    vidx = torch.from_numpy(item["vidx"]).long().to(device)
    with torch.no_grad():
        out = net(pfeat, vfeat, verts, faces, pdense, vidx)
    return out["pts"][0].cpu().numpy().astype(np.float32)


def gauss_pts(item, pts, iters):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    col = np.tile(np.array([[0.6, 0.55, 0.5]], np.float32), (len(pts), 1))
    g = GS.init_gaussians(pts, item["ndense"], col, curv=None, scale_mul=1.0).to(dev)
    gp, gn, _ = GS.optimize_gaussians(g, item["rgb"], item["depth"], item["normal"],
                                      item["mask"], item["K"], item["w2c"],
                                      C.IMG, C.IMG, iters=iters, lr=C.GAUSS_LR)
    return gp, gn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=C.DATA_ROOT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--baseline", default="pix2vox")
    ap.add_argument("--gauss_iters", type=int, default=200)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def run_pre(p, tag):
        if os.path.exists(os.path.join(a.root, "pre", tag, p)):
            return os.path.join(a.root, "pre", tag, p)
        return os.path.join(a.root, "pre", "joint", p)

    samples = []
    with open(os.path.join(a.root, "manifest.json"), encoding="utf-8") as f:
        for s in json.load(f)["samples"]:
            if s["split"] == "test" and s["view"] == 0:
                samples.append(s)

    # 选与“本文几何”误差中位数附近、且互不重复的样本
    net = DualBranch(use_mesh=True).to(device)
    net.load_state_dict(torch.load(os.path.join(a.root, "runs", "dual_full_s%d.pt" % a.seed),
                                   map_location=device))
    net.eval()
    base = build_base(a.baseline).to(device)
    bk = os.path.join(a.root, "runs", "base_%s_s%d.pt" % (a.baseline, a.seed))
    base.load_state_dict(torch.load(bk, map_location=device))
    base.eval()

    scored = []
    for s in samples:
        p = run_pre(s["file"], "joint")
        if not os.path.exists(p):
            continue
        item = dict(np.load(p))
        m = np.asarray(item["mask"]) > 0
        # 只挑取景正常的样本（掩膜不触边、真值中位半径足够大），
        # 避免定性图里出现渲染阶段就取景失败的个例
        if m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any():
            continue
        if float(np.median(np.linalg.norm(np.asarray(item["gt_pts"]), axis=1))) < 0.22:
            continue
        pts = forward_dual(net, item, device)
        scored.append((cd_l1(pts, item["gt_pts"]), s, p, pts))
    scored.sort(key=lambda t: t[0])
    if not scored:
        raise SystemExit("没有可用测试样本")
    idx = np.linspace(int(0.35 * len(scored)), int(0.65 * len(scored)), a.n).astype(int)
    picks = [scored[i] for i in np.clip(idx, 0, len(scored) - 1)]

    out_dir = a.out or os.path.join(a.root, "results", "fig")
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for k, (cd, s, p, pts) in enumerate(picks):
        item = dict(np.load(p))
        dist = cam_dist(np.asarray(item["w2c"], np.float32))
        az_in = float(s["azim"])
        az_new = az_in + 60.0
        eye = orbit_eye(np.deg2rad(az_new), np.deg2rad(C.ELEV_DEG), dist)
        w2c = look_at_cv(eye, np.zeros(3)).astype(np.float32)
        K = np.array(item["K"], np.float32)
        pn = estimate_normals(pts)
        gp, gn = gauss_pts(item, pts, a.gauss_iters)
        with torch.no_grad():
            x = torch.from_numpy(item["rgb"]).float().to(device).permute(2, 0, 1)[None] / 255.0
            bp = base(x)[0].cpu().numpy().astype(np.float32)
        bn = estimate_normals(bp)

        panels = [item["rgb"].astype(np.float32) / 255.0,
                  splat_panel(item["gt_pts"], item["gt_normals"], K, w2c, eye, 0.7),
                  splat_panel(pts, pn, K, w2c, eye),
                  splat_panel(gp, gn, K, w2c, eye),
                  splat_panel(bp, bn, K, w2c, eye)]
        from PIL import Image
        arr = np.concatenate([np.clip(q, 0, 1) for q in panels], axis=1)
        fn = os.path.join(out_dir, "row%d.png" % k)
        Image.fromarray((arr * 255).astype(np.uint8)).save(fn)
        rows.append({"file": fn, "uid": s["uid"], "azim_in": az_in, "azim_new": az_new,
                     "cd": float(cd)})
        print("row%d uid=%s CD=%.2f(1e-4) -> %s" % (k, s["uid"][:8], cd * 1e4, fn), flush=True)
    with open(os.path.join(out_dir, "rows.json"), "w", encoding="utf-8") as f:
        json.dump({"rows": rows, "baseline": a.baseline, "seed": a.seed}, f,
                  ensure_ascii=False, indent=1)
    print("写出", os.path.join(out_dir, "rows.json"))


if __name__ == "__main__":
    main()

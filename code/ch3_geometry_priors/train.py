# -*- coding: utf-8 -*-
"""训练：法线分支 / 双分支重建（含消融变体）/ 四个基线

用法：
  python -m ch3.train --task normal --seed 0
  python -m ch3.train --task dual --variant full --seed 0
  python -m ch3.train --task base --model pix2vox --seed 0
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
from .model import DualBranch
from .priors import NormalNet

VARIANTS = {
    "full": {"use_mesh": True, "w_lap": C.W_LAP, "w_nc": C.W_NC, "joint": True},
    "no_dual": {"use_mesh": False, "w_lap": C.W_LAP, "w_nc": C.W_NC, "joint": True},
    "no_multi_loss": {"use_mesh": True, "w_lap": 0.0, "w_nc": 0.0, "joint": True},
    "no_joint": {"use_mesh": True, "w_lap": C.W_LAP, "w_nc": C.W_NC, "joint": False},
}

N_SUB = 4096          # 训练时 Chamfer 采样点数（显存/速度折中）
EPOCHS = 20
TAG = ""              # 权重探测时的检查点后缀
PRE_TAG = ""          # 预处理目录（pre/<tag>），空则按 joint/nojoint


def runs_dir(root):
    d = os.path.join(root, "runs")
    os.makedirs(d, exist_ok=True)
    return d


def load_samples(root, split, joint=True, pre_tag=""):
    with open(os.path.join(root, "manifest.json"), encoding="utf-8") as f:
        samples = json.load(f)["samples"]
    tag = pre_tag or ("joint" if joint else "nojoint")
    out = []
    for s in samples:
        if s["split"] != split:
            continue
        p = os.path.join(root, "pre", tag, s["file"])
        if os.path.exists(p):
            out.append((s, p))
    return out


def rgb_tensor(npz, device):
    x = torch.from_numpy(npz["rgb"]).float().to(device).permute(2, 0, 1)[None] / 255.0
    return x


def sample_items(items, cache_max=600):
    """把 pre npz 读进内存（样本量小，避免反复解压）。"""
    store = []
    for s, p in items[:cache_max]:
        store.append((s, dict(np.load(p))))
    return store


# ---------------------------- 法线分支 ----------------------------

def train_normal(root, seed, device="cuda"):
    with open(os.path.join(root, "manifest.json"), encoding="utf-8") as f:
        samples = json.load(f)["samples"]
    data = {"train": [], "val": []}
    for s in samples:
        p = os.path.join(root, "cache", s["file"])
        if not os.path.exists(p):
            continue
        z = np.load(p)
        if s["split"] in ("train", "val"):
            data[s["split"]].append((z["rgb"], z["normal"], z["nmask"]))
    torch.manual_seed(seed)
    net = NormalNet().to(device)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    best = 1e9
    out = os.path.join(runs_dir(root), "normal_s%d.pt" % seed)
    for ep in range(40):
        net.train()
        idx = np.random.default_rng(seed * 100 + ep).permutation(len(data["train"]))
        tot = 0.0
        for j in idx:
            rgb, nrm, nm = data["train"][j]
            x = torch.from_numpy(rgb).float().to(device).permute(2, 0, 1)[None] / 255.0
            y = torch.from_numpy(nrm).float().to(device).permute(2, 0, 1)[None]
            m = torch.from_numpy(nm.astype(np.float32)).to(device)[None, None]
            loss = ((1 - (net(x) * y).sum(1, keepdim=True)).abs() * m).sum() / m.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss)
        if ep % 2 == 0 or ep == 39:
            v = evaluate_normal(net, data["val"], device)
            print("[normal s%d] ep %d loss %.4f val %.4f" % (seed, ep, tot / max(len(idx), 1), v),
                  flush=True)
            if v < best:
                best = v
                torch.save(net.state_dict(), out)
    print("saved", out, "best val %.4f" % best)


@torch.no_grad()
def evaluate_normal(net, val, device):
    net.eval()
    tot, cnt = 0.0, 0
    for rgb, nrm, nm in val[:60]:
        x = torch.from_numpy(rgb).float().to(device).permute(2, 0, 1)[None] / 255.0
        y = torch.from_numpy(nrm).float().to(device).permute(2, 0, 1)[None]
        m = torch.from_numpy(nm.astype(np.float32)).to(device)[None, None]
        n = net(x)
        tot += float(((1 - (n * y).sum(1, keepdim=True)).abs() * m).sum() / m.sum().clamp_min(1))
        cnt += 1
    return tot / max(cnt, 1)


# ---------------------------- 双分支 ----------------------------

def _loss_dual(out, item, cfg):
    dev = out["pts"].device
    gt = torch.from_numpy(item["gt_pts"]).float().to(dev)[None]
    ps = out["pts"][:, ::4]
    gs = gt[:, ::4]
    l_cd = G.chamfer_l1(ps[0], gs[0])
    faces = torch.from_numpy(item["F"]).long().to(dev)
    verts = out["verts"]
    l_lap = verts.sum() * 0.0
    if cfg["w_lap"] > 0:
        L = G.laplacian_matrix(len(verts[0]), faces.cpu().numpy())
        idx, val, nv = G.dense_to_sparse(L)
        l_lap = G.laplacian_loss(verts, idx.to(dev), val.to(dev), nv)
    l_nc = verts.sum() * 0.0
    if cfg["w_nc"] > 0:
        pairs = G.adjacent_face_pairs(faces.cpu().numpy())
        fn = G.face_normals(verts, faces)
        l_nc = G.normal_consistency_loss(fn, torch.from_numpy(pairs).long().to(dev))
    return C.W_CD * l_cd + cfg["w_lap"] * l_lap + cfg["w_nc"] * l_nc, float(l_cd)


def train_dual(root, variant, seed, device="cuda"):
    cfg = VARIANTS[variant]
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr = sample_items(load_samples(root, "train", cfg["joint"], PRE_TAG))
    va = sample_items(load_samples(root, "val", cfg["joint"], PRE_TAG), cache_max=200)
    net = DualBranch(use_mesh=cfg["use_mesh"]).to(device)
    opt = torch.optim.Adam(net.parameters(), C.LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    out = os.path.join(runs_dir(root), "dual_%s%s_s%d.pt" % (variant, TAG, seed))
    best = 1e9
    for ep in range(EPOCHS):
        net.train()
        order = np.random.default_rng(seed * 1000 + ep).permutation(len(tr))
        tot = cnt = 0.0
        t0 = time.time()
        for k in range(0, len(order), 4):
            opt.zero_grad(set_to_none=True)
            acc = 0.0
            nb = 0
            for j in order[k:k + 4]:
                item = tr[j][1]
                pfeat = torch.from_numpy(item["pfeat"]).float().to(device)[None]
                vfeat = torch.from_numpy(item["vfeat"]).float().to(device)[None]
                verts = torch.from_numpy(item["V"]).float().to(device)[None]
                faces = torch.from_numpy(item["F"]).long().to(device)
                pdense = torch.from_numpy(item["pdense"]).float().to(device)
                vidx = torch.from_numpy(item["vidx"]).long().to(device)
                res = net(pfeat, vfeat, verts, faces, pdense, vidx)
                loss, cd = _loss_dual(res, item, cfg)
                acc = acc + loss
                tot += cd
                nb += 1
            (acc / max(nb, 1)).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            cnt += nb
        sched.step()
        if ep % 2 == 0 or ep == EPOCHS - 1:
            vcd = eval_dual(net, va, cfg, device)
            print("[dual %s s%d] ep %d trainCD %.3f valCD %.3f  %.0fs"
                  % (variant, seed, ep, tot / max(cnt, 1), vcd, time.time() - t0), flush=True)
            if vcd < best:
                best = vcd
                torch.save(net.state_dict(), out)
    print("saved", out, "best val CD %.4f" % best)


@torch.no_grad()
def eval_dual(net, va, cfg, device):
    from .metrics import cd_l1
    net.eval()
    tot = 0.0
    for _, item in va:
        pfeat = torch.from_numpy(item["pfeat"]).float().to(device)[None]
        vfeat = torch.from_numpy(item["vfeat"]).float().to(device)[None]
        verts = torch.from_numpy(item["V"]).float().to(device)[None]
        faces = torch.from_numpy(item["F"]).long().to(device)
        pdense = torch.from_numpy(item["pdense"]).float().to(device)
        vidx = torch.from_numpy(item["vidx"]).long().to(device)
        out = net(pfeat, vfeat, verts, faces, pdense, vidx)
        tot += cd_l1(out["pts"][0].cpu().numpy(), item["gt_pts"])
    return tot / max(len(va), 1)


# ---------------------------- 基线 ----------------------------

def occupancy_target(gt_pts, res=32, mult=1.2):
    """GT 点云 -> 体素占据目标（Pix2Vox 的监督信号）。

    该基线的解码末端是“取占据体素中心 + 抖动”，本身不可微，
    因此训练改用体素占据 BCE（与其原论文的监督形式一致），
    推理时再由占据场提取表面点参与统一评测。
    """
    from scipy.spatial import cKDTree
    from .metrics import normalize_pts
    p = normalize_pts(gt_pts)
    lin = np.linspace(-0.5, 0.5, res)
    zz, yy, xx = np.meshgrid(lin, lin, lin, indexing="ij")
    centers = np.stack([xx, yy, zz], -1).reshape(-1, 3)
    d, _ = cKDTree(p).query(centers, k=1)
    tau = mult * (1.0 / max(res - 1, 1))
    return torch.from_numpy((d < tau).astype(np.float32))


def train_base(root, model_name, seed, device="cuda"):
    from scipy.spatial import cKDTree
    from .metrics import normalize_pts
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr = sample_items(load_samples(root, "train", True))
    va = sample_items(load_samples(root, "val", True), cache_max=120)
    net = build_base(model_name).to(device)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    out = os.path.join(runs_dir(root), "base_%s_s%d.pt" % (model_name, seed))
    occ_cache = {}
    best = 1e9
    for ep in range(EPOCHS):
        net.train()
        order = np.random.default_rng(seed * 777 + ep).permutation(len(tr))
        tot = cnt = 0.0
        for k in range(0, len(order), 4):
            opt.zero_grad(set_to_none=True)
            acc = 0.0
            nb = 0
            for j in order[k:k + 4]:
                item = tr[j][1]
                x = rgb_tensor(item, device)
                gt = torch.from_numpy(item["gt_pts"]).float().to(device)[None]
                if model_name == "srn":
                    xyz = (torch.rand(1, 4096, 3, device=device) - 0.5) * 1.0
                    gtp = normalize_pts(item["gt_pts"])
                    d, _ = cKDTree(gtp).query(xyz[0].cpu().numpy(), k=1)
                    lbl = torch.from_numpy((d < 0.03).astype(np.float32)).to(device)[None]
                    logit = net.logits(x, xyz)
                    loss = F.binary_cross_entropy_with_logits(logit, lbl)
                elif model_name == "pix2vox":
                    if j not in occ_cache:
                        occ_cache[j] = occupancy_target(item["gt_pts"]).to(device)
                    tgt = occ_cache[j]
                    logit = net.occupancy(x)
                    loss = F.binary_cross_entropy_with_logits(
                        logit.reshape(-1), tgt.reshape(-1))
                else:
                    pts = net(x)
                    loss = G.chamfer_l1(pts[0][::4], gt[0][::4])
                acc = acc + loss
                nb += 1
            (acc / max(nb, 1)).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            cnt += nb
        if ep % 4 == 0 or ep == EPOCHS - 1:
            v = eval_base(net, va, model_name, device)
            print("[base %s s%d] ep %d valCD %.3f" % (model_name, seed, ep, v), flush=True)
            if v < best:
                best = v
                torch.save(net.state_dict(), out)
    print("saved", out, "best %.4f" % best)


@torch.no_grad()
def eval_base(net, va, model_name, device):
    from .metrics import cd_l1
    net.eval()
    tot = 0.0
    for _, item in va:
        x = rgb_tensor(item, device)
        pts = net(x)[0].cpu().numpy()
        tot += cd_l1(pts, item["gt_pts"])
    return tot / max(len(va), 1)


def main():
    global EPOCHS, TAG, PRE_TAG
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=C.DATA_ROOT)
    ap.add_argument("--task", choices=["normal", "dual", "base"], required=True)
    ap.add_argument("--variant", default="full")
    ap.add_argument("--model", default="pix2vox")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--pre_tag", default="")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    EPOCHS = a.epochs
    TAG = a.tag
    PRE_TAG = a.pre_tag
    if a.task == "normal":
        train_normal(a.root, a.seed, a.device)
    elif a.task == "dual":
        train_dual(a.root, a.variant, a.seed, a.device)
    else:
        train_base(a.root, a.model, a.seed, a.device)


if __name__ == "__main__":
    main()

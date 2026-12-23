# -*- coding: utf-8 -*-
"""评价指标：CD-L1、F-score@τ、法线一致性(NC)；与第五章同一归一化口径"""
import numpy as np


def normalize_pts(p):
    """质心居中、最大半径归一（单视图绝对尺度不可观测，故统一归一化后比较）。"""
    p = np.asarray(p, np.float64)
    p = p - p.mean(0, keepdims=True)
    r = np.linalg.norm(p, axis=1).max()
    return (p / max(r, 1e-12)).astype(np.float32)


def _nn(a, b):
    from scipy.spatial import cKDTree
    d, i = cKDTree(b).query(a, k=1)
    return d, i


def cd_l1(pred, gt):
    p, g = normalize_pts(pred), normalize_pts(gt)
    d1, _ = _nn(p, g)
    d2, _ = _nn(g, p)
    return float(0.5 * (d1.mean() + d2.mean()))


def f_score(pred, gt, tau=0.01):
    p, g = normalize_pts(pred), normalize_pts(gt)
    d1, _ = _nn(p, g)
    d2, _ = _nn(g, p)
    prec = float((d1 < tau).mean())
    rec = float((d2 < tau).mean())
    return float(2 * prec * rec / max(prec + rec, 1e-9))


def normal_consistency(pred, pred_n, gt, gt_n):
    """GT 每个最近邻预测点的法线夹角余弦绝对值均值。"""
    p, g = normalize_pts(pred), normalize_pts(gt)
    # 归一化只做平移缩放，法线不变
    _, idx = _nn(g, p)
    pn = np.asarray(pred_n, np.float64)[idx]
    pn = pn / np.maximum(np.linalg.norm(pn, axis=1, keepdims=True), 1e-12)
    gn = np.asarray(gt_n, np.float64)
    gn = gn / np.maximum(np.linalg.norm(gn, axis=1, keepdims=True), 1e-12)
    return float(np.abs((pn * gn).sum(1)).mean())


def estimate_normals(pts, k=16):
    """PCA 法线估计（所有方法统一使用，保证跨方法可比）。"""
    from scipy.spatial import cKDTree
    p = normalize_pts(pts)
    tree = cKDTree(p)
    d, idx = tree.query(p, k=min(k, len(p)))
    nb = p[idx]
    nb = nb - nb.mean(1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", nb, nb)
    w, v = np.linalg.eigh(cov)
    return v[:, :, 0].astype(np.float32)


def all_metrics(pred, pred_n, gt, gt_n, tau=0.01):
    """一次 KD 树查询同时给出 CD-L1 / CD-L2 / 多阈值 F-score / NC。"""
    p, g = normalize_pts(pred), normalize_pts(gt)
    d1, _ = _nn(p, g)
    d2, _ = _nn(g, p)
    out = {"cd_l1": float(0.5 * (d1.mean() + d2.mean())),
           "cd_l2": float(0.5 * ((d1 ** 2).mean() + (d2 ** 2).mean()))}
    for t in (0.01, 0.03, 0.05):
        prec = float((d1 < t).mean())
        rec = float((d2 < t).mean())
        out["f%02d" % int(round(t * 100))] = float(2 * prec * rec / max(prec + rec, 1e-9))
    out["f_score"] = out["f%02d" % int(round(tau * 100))]
    out["nc"] = normal_consistency(pred, pred_n, gt, gt_n)
    return out

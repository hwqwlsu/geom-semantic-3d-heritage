# -*- coding: utf-8 -*-
"""结果汇总：跨种子均值±标准差、配对 Wilcoxon 检验、CSV 输出

用法：python -m ch3.report [--root DIR] [--seeds 0,1,2,3,4]
"""
import argparse
import csv
import glob
import json
import os
import statistics as st

import numpy as np
from scipy.stats import wilcoxon

from . import config as C

METHODS = ["geom", "gauss", "no_dual", "no_multi_loss", "no_joint",
           "pix2vox", "p2m", "atlasnet", "srn"]
NICE = {"geom": "本文(仅几何)", "gauss": "本文(+高斯优化)", "no_dual": "去掉双分支",
        "no_multi_loss": "去掉多分量损失", "no_joint": "去掉深度—法线联合优化",
        "pix2vox": "Pix2Vox", "p2m": "Pixel2Mesh", "atlasnet": "AtlasNet", "srn": "SRN"}


def load(root, method, seed):
    p = os.path.join(root, "results", "%s_s%d" % (method, seed), "results.json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def key(rec):
    return (rec["uid"], rec["view"])


def aggregate(root, seeds):
    rows = []
    store = {}
    for m in METHODS:
        per_seed = []
        for s in seeds:
            recs = load(root, m, s)
            if not recs:
                continue
            store[(m, s)] = {key(r): r for r in recs}
            per_seed.append((s,
                             st.mean([r["cd_l1"] for r in recs]) * 1e3,
                             st.mean([r.get("cd_l2", 0.0) for r in recs]) * 1e3,
                             st.mean([r.get("f01", r["f_score"]) for r in recs]),
                             st.mean([r.get("f05", r["f_score"]) for r in recs]),
                             st.mean([r["nc"] for r in recs]),
                             st.mean([r["t_total"] for r in recs])))
        if not per_seed:
            continue
        cds = [x[1] for x in per_seed]
        cd2 = [x[2] for x in per_seed]
        f1 = [x[3] for x in per_seed]
        f5 = [x[4] for x in per_seed]
        ncs = [x[5] for x in per_seed]
        ts = [x[6] for x in per_seed]
        rows.append({
            "method": m, "name": NICE[m], "n_seed": len(per_seed),
            "cd_mean": st.mean(cds), "cd_std": st.stdev(cds) if len(cds) > 1 else 0.0,
            "cd2_mean": st.mean(cd2), "cd2_std": st.stdev(cd2) if len(cd2) > 1 else 0.0,
            "f1_mean": st.mean(f1), "f1_std": st.stdev(f1) if len(f1) > 1 else 0.0,
            "f5_mean": st.mean(f5), "f5_std": st.stdev(f5) if len(f5) > 1 else 0.0,
            "nc_mean": st.mean(ncs), "nc_std": st.stdev(ncs) if len(ncs) > 1 else 0.0,
            "t_mean": st.mean(ts),
            "cd_per_seed": " ".join("%.2f" % x for x in cds),
        })
    return rows, store


def paired(store, a, b, seeds, metric="cd_l1"):
    """同种子同样本配对：返回 (胜,负,n,Δ均值, p值)"""
    wins = losses = 0
    deltas, diffs = [], []
    for s in seeds:
        ra, rb = store.get((a, s)), store.get((b, s))
        if not ra or not rb:
            continue
        for k in ra:
            if k not in rb:
                continue
            d = ra[k][metric] - rb[k][metric]
            diffs.append(d)
            deltas.append(d)
            if d < 0:
                wins += 1
            elif d > 0:
                losses += 1
    if len(diffs) < 8:
        return wins, losses, len(diffs), float("nan"), float("nan")
    try:
        p = float(wilcoxon(diffs).pvalue)
    except Exception:
        p = float("nan")
    return wins, losses, len(diffs), float(np.mean(deltas) * 1e3), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=C.DATA_ROOT)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(",") if x.strip()]
    rows, store = aggregate(a.root, seeds)

    out_csv = os.path.join(a.root, "table3_1.csv")
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "name", "n_seed", "CD-L1(x1e-3) mean", "std",
                    "CD-L2(x1e-3) mean", "std", "F@0.01 mean", "std",
                    "F@0.05 mean", "std", "NC mean", "std", "time(s)", "per_seed_CD"])
        for r in rows:
            w.writerow([r["method"], r["name"], r["n_seed"],
                        "%.2f" % r["cd_mean"], "%.2f" % r["cd_std"],
                        "%.2f" % r["cd2_mean"], "%.2f" % r["cd2_std"],
                        "%.4f" % r["f1_mean"], "%.4f" % r["f1_std"],
                        "%.3f" % r["f5_mean"], "%.4f" % r["f5_std"],
                        "%.3f" % r["nc_mean"], "%.4f" % r["nc_std"],
                        "%.3f" % r["t_mean"], r["cd_per_seed"]])
    print("写出", out_csv)
    print("\n%-16s %6s %20s %16s %16s %15s %10s" % ("方法", "种子", "CD-L1(x1e-3)",
                                                    "F@0.01", "F@0.05", "NC", "耗时(s)"))
    for r in rows:
        print("%-16s %6d %10.2f±%-8.2f %7.4f±%-6.4f %7.3f±%-6.3f %8.3f±%-6.3f %8.2f"
              % (r["name"], r["n_seed"], r["cd_mean"], r["cd_std"], r["f1_mean"],
                 r["f1_std"], r["f5_mean"], r["f5_std"], r["nc_mean"], r["nc_std"],
                 r["t_mean"]))

    # 配对显著性
    lines = ["", "== 配对 Wilcoxon（CD-L1，同种子同样本）=="]
    base = "geom"
    for m in ["gauss", "no_dual", "no_multi_loss", "no_joint", "pix2vox", "p2m",
              "atlasnet", "srn"]:
        if (m, seeds[0]) not in store:
            continue
        w, l, n, d, p = paired(store, base, m, seeds)
        lines.append("geom vs %-13s 胜/负=%4d/%4d n=%5d ΔCD=%+7.2f(×1e-3) p=%.2e"
                     % (m, w, l, n, d, p))
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(a.root, "significance.txt"), "w", encoding="utf-8") as fh:
        fh.write(txt + "\n")
    print("\n写出", os.path.join(a.root, "significance.txt"))

    # 表3.2：以“完整模型（含高斯优化）”为参照的组件消融
    full = "gauss"
    abl_rows = []
    for m in [full, "geom", "no_dual", "no_multi_loss", "no_joint"]:
        r = next((x for x in rows if x["method"] == m), None)
        if r is None:
            continue
        if m == full:
            abl_rows.append((r, 0.0, 0.0, 0.0, 0))
        else:
            w, l, n, d, p = paired(store, full, m, seeds)
            abl_rows.append((r, d, r["f5_mean"], r["nc_mean"], p))
    out2 = os.path.join(a.root, "table3_2.csv")
    with open(out2, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "CD-L1(x1e-3)", "ΔCD-L1", "F@0.05", "NC", "p(配对)"])
        for r, d, f5, nc, p in abl_rows:
            w.writerow([r["name"], "%.2f" % r["cd_mean"], "%+.2f" % d,
                        "%.3f" % f5, "%.3f" % nc,
                        "" if r["method"] == full else ("%.2e" % p)])
    print("写出", out2)


if __name__ == "__main__":
    main()

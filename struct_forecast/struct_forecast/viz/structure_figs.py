"""구조 결과 그림: 피험자 prior, 코호트."""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd

from ..structure.prior import StructuralPrior
from .common import brain_axial, electrode_xy, hemi_lines, plt, save, topomap


def subject_figure(prior_path, out_png):
    """피험자 1명: 연결 행렬, 길이 행렬, 길이와 거리, 뇌 투영, 노드 편차, 리드필드."""
    p = StructuralPrior.load(prior_path)
    fig, ax = plt.subplots(2, 3, figsize=(15, 9))
    W = np.log1p(p.W_raw)
    im = ax[0, 0].imshow(W, cmap="magma")
    hemi_lines(ax[0, 0])
    ax[0, 0].set_title("log(1 + SIFT2 weight)  [L | R]")
    fig.colorbar(im, ax=ax[0, 0], fraction=0.046)
    im = ax[0, 1].imshow(np.where(p.W_raw > 0, p.L_mm, np.nan), cmap="viridis")
    hemi_lines(ax[0, 1])
    ax[0, 1].set_title("mean fiber length (mm)")
    fig.colorbar(im, ax=ax[0, 1], fraction=0.046)
    D = p.D_mm
    iu = np.triu_indices_from(D, 1)
    on = p.W_raw[iu] > 0
    ax[0, 2].scatter(D[iu][on], p.L_mm[iu][on], s=4, alpha=0.5)
    lim = [0, max(D[iu].max(), p.L_mm[iu].max())]
    ax[0, 2].plot(lim, lim, "k--", lw=0.6)
    ax[0, 2].set_xlabel("Euclidean distance (mm)")
    ax[0, 2].set_ylabel("fiber length (mm)")
    r = p.qc.get("len_dist_r", np.nan)
    ax[0, 2].set_title(f"length vs distance  r={r:.2f}  (QC: >0.5)")
    strength = p.W.sum(1)
    brain_axial(ax[1, 0], p.centroids_mm, sizes=20 + 200 * strength / max(strength.max(), 1e-9), W=p.W,
                title=f"nodes ∝ strength, top 8% edges   {'QC pass' if p.qc.get('pass') else p.qc.get('flags')}")
    if p.node_dev is not None:
        o = np.argsort(-p.node_dev)[:15]
        ax[1, 1].barh(range(15)[::-1], p.node_dev[o], color="#e07a5f")
        ax[1, 1].set_yticks(range(15)[::-1])
        ax[1, 1].set_yticklabels([p.labels[i] for i in o], fontsize=7)
        ax[1, 1].set_title(f"node deviation from template (global {p.global_dev:.3f})")
    else:
        ax[1, 1].text(0.5, 0.5, "no template yet (run cohort step)", ha="center")
    if p.K is not None:
        xy = electrode_xy(p.ch_names) if p.ch_names else None
        k = p.labels.index("pericalcarine-lh") if "pericalcarine-lh" in p.labels else 0
        if xy is not None:
            topomap(ax[1, 2], xy, p.K[:, k], f"leadfield of {p.labels[k]}")
        else:
            ax[1, 2].bar(range(p.K.shape[1]), np.linalg.norm(p.K, axis=0))
            ax[1, 2].set_title("leadfield column norm per region")
    else:
        ax[1, 2].text(0.5, 0.5, "no leadfield", ha="center")
    fig.suptitle(f"sub-{p.subject} structure", fontsize=12)
    return save(fig, out_png)


def cohort_figure(struct_out, out_png, trans_dir=None, max_priors=400):
    """코호트: 템플릿, QC, 구조 편차, 영역별 평균 편차, 정합 오차."""
    qc = pd.read_csv(os.path.join(struct_out, "cohort_qc.csv"), dtype={"subject": str})
    dev = pd.read_csv(os.path.join(struct_out, "deviation.csv"), dtype={"subject": str})
    t = np.load(os.path.join(struct_out, "template.npz"))
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    im = ax[0, 0].imshow(t["W_template"], cmap="magma")
    hemi_lines(ax[0, 0])
    ax[0, 0].set_title(f"consensus template (train n={int(t['n_train'])})")
    fig.colorbar(im, ax=ax[0, 0], fraction=0.046)
    inc = qc["include"].astype(bool)
    ax[0, 1].scatter(qc["density"], qc.get("len_dist_r", 0), c=np.where(inc, "#1f5f8b", "#d62728"), s=8)
    ax[0, 1].set_xlabel("density"); ax[0, 1].set_ylabel("length-distance r")
    ax[0, 1].set_title(f"QC: included {int(inc.sum())}/{len(qc)} (red = excluded)")
    for s, g in dev.groupby("split"):
        ax[0, 2].hist(g.global_dev, bins=30, alpha=0.5, label=f"{s} (n={len(g)})")
    ax[0, 2].legend(fontsize=7); ax[0, 2].set_xlabel("global_dev"); ax[0, 2].set_title("deviation from template by split")
    if "site" in dev and dev.site.notna().any():
        sites = sorted(dev.site.dropna().unique())
        ax[1, 0].boxplot([dev[dev.site == s].global_dev.values for s in sites])
        ax[1, 0].set_xticks(range(1, len(sites) + 1), sites)
        ax[1, 0].set_title("global_dev by site")
    else:
        ax[1, 0].text(0.5, 0.5, "no site info", ha="center")
    files = sorted(glob.glob(os.path.join(struct_out, "priors", "sub-*_prior.npz")))[:max_priors]
    nd = [StructuralPrior.load(f).node_dev for f in files]
    nd = [x for x in nd if x is not None]
    if nd:
        labels = StructuralPrior.load(files[0]).labels
        m = np.mean(nd, 0)
        o = np.argsort(-m)[:15]
        ax[1, 1].barh(range(15)[::-1], m[o], color="#e07a5f")
        ax[1, 1].set_yticks(range(15)[::-1]); ax[1, 1].set_yticklabels([labels[i] for i in o], fontsize=7)
        ax[1, 1].set_title(f"mean node deviation (n={len(nd)})")
    js = glob.glob(os.path.join(trans_dir, "*-coreg.json")) if trans_dir else []
    if js:
        err = [json.load(open(j))["median_err_mm"] for j in js]
        ax[1, 2].hist(err, bins=30, color="#5fa8d3")
        ax[1, 2].axvline(10, color="r", ls="--", lw=0.8)
        ax[1, 2].set_xlabel("median electrode-scalp distance (mm)")
        ax[1, 2].set_title(f"EEG-MRI coregistration (>{10} mm: {sum(e > 10 for e in err)}/{len(err)})")
    else:
        ax[1, 2].text(0.5, 0.5, "no coregistration results (template mode)", ha="center")
    fig.suptitle("cohort structure summary", fontsize=12)
    return save(fig, out_png)

# 코호트 보고서

from __future__ import annotations

import os

import numpy as np


# 코호트 그림과 summary.md 저장
def cohort_report(out_dir, priors, qc, dev, W_t, keep):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rd = os.path.join(out_dir, "report")
    os.makedirs(rd, exist_ok=True)
    fig, ax = plt.subplots(1, 4, figsize=(18, 4))
    im = ax[0].imshow(W_t, cmap="viridis")
    ax[0].set_title(f"consensus template (edges {int(keep.sum() / 2)})")
    fig.colorbar(im, ax=ax[0], fraction=0.046)
    ax[1].scatter(qc["density"], qc.get("len_dist_r", np.zeros(len(qc))), c=np.where(qc["include"], "C0", "C3"), s=12)
    ax[1].set_xlabel("density"); ax[1].set_ylabel("length-distance r"); ax[1].set_title("QC (red = excluded)")
    if "site" in dev and dev["site"].notna().any():
        for s, g in dev.groupby("site"):
            ax[2].hist(g.global_dev, bins=20, alpha=0.5, label=str(s))
        ax[2].legend(fontsize=8)
    else:
        ax[2].hist(dev.global_dev, bins=20)
    ax[2].set_title("global deviation from template"); ax[2].set_xlabel("mean |z|")
    p = max(priors, key=lambda q: q.global_dev or 0)
    ax[3].imshow(p.edge_z, cmap="RdBu_r", vmin=-4, vmax=4)
    ax[3].set_title(f"edge z, most deviant: {p.subject}")
    fig.tight_layout()
    fig.savefig(os.path.join(rd, "cohort_overview.png"), dpi=120)
    plt.close(fig)

    lines = ["# 구조 모듈 코호트 요약", "",
             f"- 피험자 {len(qc)}명, 포함 {int(qc.include.sum())}명 (QC 플래그 {int((~qc['pass'].astype(bool)).sum())}, "
             f"코호트 이상치 {int(qc.outlier.sum())})",
             f"- 분할: " + ", ".join(f"{k} {v}" for k, v in dev.split.value_counts().items()),
             f"- 템플릿 합의 엣지 {int(keep.sum() / 2)}개 (밀도 {keep[np.triu_indices_from(keep, 1)].mean():.2f})",
             f"- global_dev: 중앙값 {dev.global_dev.median():.3f}, 상위 5%: {dev.global_dev.quantile(0.95):.3f}",
             "", "## 제외 피험자", ""]
    ex = qc[~qc.include]
    lines += [f"- {r.subject}: {r.flags or '코호트 이상치'}" for r in ex.itertuples()] or ["- 없음"]
    lines += ["", "## 편차 상위 5명", ""]
    lines += [f"- {r.subject} ({r.split}): {r.global_dev:.3f} - {r.top_dev_nodes}"
              for r in dev.sort_values("global_dev", ascending=False).head(5).itertuples()]
    open(os.path.join(rd, "summary.md"), "w").write("\n".join(lines) + "\n")

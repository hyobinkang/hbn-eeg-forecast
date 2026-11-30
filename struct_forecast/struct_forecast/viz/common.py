"""시각화 공통 함수: 전극 2D 좌표, topomap, 뇌 투영, 저장."""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COND_COLOR = {"own": "#1f5f8b", "template": "#5fa8d3", "shuffled": "#b0b0b0", "none": "#e07a5f", "-": "#333333"}


def save(fig, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def electrode_xy(ch_names, montage="GSN-HydroCel-129"):
    """표준 몽타주 3D 좌표를 방위 등거리 투영한다. mne가 없거나 채널이 없으면 None."""
    try:
        import mne
        pos = mne.channels.make_standard_montage(montage).get_positions()["ch_pos"]
    except Exception:
        return None
    P = []
    for c in ch_names:
        if c not in pos:
            return None
        P.append(pos[c])
    P = np.asarray(P, float)
    P = P - P.mean(0) * np.array([1, 1, 0])
    r = np.linalg.norm(P, axis=1)
    theta = np.arccos(np.clip(P[:, 2] / r, -1, 1))          # 정수리 기준 각도
    phi = np.arctan2(P[:, 1], P[:, 0])
    return np.stack([theta * np.cos(phi), theta * np.sin(phi)], 1)


def topomap(ax, xy, values, title="", vlim=None, cmap="RdBu_r"):
    """삼각분할 보간 topomap."""
    import matplotlib.tri as mtri
    v = np.asarray(values, float)
    m = vlim or float(np.nanmax(np.abs(v))) or 1.0
    tri = mtri.Triangulation(xy[:, 0], xy[:, 1])
    cs = ax.tricontourf(tri, v, levels=21, cmap=cmap, vmin=-m, vmax=m)
    ax.scatter(xy[:, 0], xy[:, 1], s=2, c="k")
    rr = np.abs(xy).max() * 1.05
    ax.add_patch(plt.Circle((0, 0), rr, fill=False, lw=0.8))
    ax.plot([-0.08 * rr, 0, 0.08 * rr], [rr, rr * 1.1, rr], "k-", lw=0.8)     # 코, +y가 앞
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=8)
    return cs


def brain_axial(ax, centroids_mm, sizes=None, colors=None, W=None, top_frac=0.08, title="", cmap="viridis"):
    """영역 중심을 위에서 본 투영과 강한 엣지."""
    C = np.asarray(centroids_mm)
    if W is not None:
        iu = np.triu_indices_from(W, 1)
        w = W[iu]
        if (w > 0).any():
            thr = np.quantile(w[w > 0], 1 - top_frac)
            for i, j, val in zip(iu[0], iu[1], w):
                if val >= thr:
                    ax.plot(C[[i, j], 0], C[[i, j], 1], "-", color="#999999", lw=0.4 + 1.5 * val / w.max(), alpha=0.6)
    kw = {"c": colors, "cmap": cmap} if colors is not None else {"color": "#1f5f8b"}
    sc = ax.scatter(C[:, 0], C[:, 1], s=20 if sizes is None else sizes, edgecolors="k", linewidths=0.3, zorder=3, **kw)
    ax.set_aspect("equal")
    ax.set_xlabel("x (L->R) mm", fontsize=7)
    ax.set_ylabel("y (P->A) mm", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.set_title(title, fontsize=9)
    return sc


def hemi_lines(ax, n=68):
    h = n // 2 - 0.5
    ax.axhline(h, color="w", lw=0.6)
    ax.axvline(h, color="w", lw=0.6)

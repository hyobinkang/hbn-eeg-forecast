# 2D 전파 영상

from __future__ import annotations

import argparse
import os

import numpy as np

from ..dynamics.propagation import FS_SIM, delays_samples, local_coeffs, simulate_sources
from ..structure.prior import StructuralPrior

LOBES = {
    "occipital": ["cuneus", "lateraloccipital", "lingual", "pericalcarine"],
    "parietal": ["inferiorparietal", "precuneus", "superiorparietal", "supramarginal", "postcentral"],
    "temporal": ["bankssts", "entorhinal", "fusiform", "inferiortemporal", "middletemporal",
                 "parahippocampal", "superiortemporal", "temporalpole", "transversetemporal"],
    "frontal": ["caudalmiddlefrontal", "lateralorbitofrontal", "medialorbitofrontal", "paracentral",
                "parsopercularis", "parsorbitalis", "parstriangularis", "precentral", "rostralmiddlefrontal",
                "superiorfrontal", "frontalpole"],
    "cingulate/insula": ["caudalanteriorcingulate", "isthmuscingulate", "posteriorcingulate",
                         "rostralanteriorcingulate", "insula"],
}
LOBE_COLOR = {"occipital": "#d62728", "parietal": "#ff7f0e", "temporal": "#2ca02c",
              "frontal": "#1f77b4", "cingulate/insula": "#9467bd"}


# 영역의 엽 판별
def lobe_of(label):
    name = label.rsplit("-", 1)[0]
    return next((k for k, v in LOBES.items() if name in v), "other")


# 영역 활동 계산
def simulate(view, entry_idx, v, tau, gain, f_local, n_ms, entry_delay_ms, pulse_ms=10.0):
    R = view.W.shape[0]
    n = int(round(n_ms / 1000 * FS_SIM)) + 1
    U = np.zeros((n, 1, R))
    t0 = int(round(entry_delay_ms / 1000 * FS_SIM))
    w = max(1, int(round(pulse_ms / 1000 * FS_SIM)))
    U[t0:t0 + w, 0, entry_idx] = 1.0
    a1, a2, norm = local_coeffs(tau, f_local)
    X = simulate_sources(view.W, view.L_m, v, gain * norm, a1, a2, n, U, 1)[:, 0]
    return X


# 2D 전파 영상 생성
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prior", required=True, help="struct_out/priors/sub-ID_prior.npz")
    ap.add_argument("--out", required=True, help=".gif 또는 .mp4 (mp4는 ffmpeg 필요). --cond가 여럿이면 이름 뒤에 조건을 붙인다")
    ap.add_argument("--cond", default="own", help="own, shuffled, none, template 중 쉼표로 여러 개")
    ap.add_argument("--entry", default="pericalcarine", help="진입 영역 이름(양반구) 또는 occipital(후두엽 8개)")
    ap.add_argument("--entry-delay-ms", type=float, default=60.0, help="자극 후 피질 진입 시점")
    ap.add_argument("--v", type=float, default=7.0, help="전도 속도 m/s")
    ap.add_argument("--tau", type=float, default=0.075)
    ap.add_argument("--gain", type=float, default=0.86)
    ap.add_argument("--f-local", type=float, default=0.0, help="0이면 1차 감쇠, 양수면 감쇠 진동 Hz")
    ap.add_argument("--ms", type=float, default=300.0)
    ap.add_argument("--step-ms", type=float, default=4.0, help="프레임 간격 (자극 후 시간)")
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--edges", type=float, default=0.10, help="배경에 그릴 강한 엣지 비율")
    ap.add_argument("--log-range", type=float, default=3.0, help="밝기 로그 범위(자릿수). 퍼진 약한 활동까지 보이게 한다")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import animation
    from matplotlib.collections import LineCollection

    pr = StructuralPrior.load(a.prior)
    labels = list(pr.labels)
    C = np.asarray(pr.centroids_mm)
    if a.entry == "occipital":
        entry = [i for i, l in enumerate(labels) if lobe_of(l) == "occipital"]
    else:
        entry = [i for i, l in enumerate(labels) if l.rsplit("-", 1)[0] == a.entry]
    if not entry:
        raise SystemExit(f"[error] 진입 영역 '{a.entry}'을 라벨에서 못 찾음")
    lobe = np.array([lobe_of(l) for l in labels])

    xy = None
    if pr.K is not None and pr.ch_names is not None:
        from .common import electrode_xy
        xy = electrode_xy(pr.ch_names)

    conds = [c for c in a.cond.split(",") if c]
    stem, ext = os.path.splitext(a.out)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    for cond in conds:
        view = pr.view(cond, seed=a.seed)
        X = simulate(view, entry, a.v, a.tau, a.gain if cond != "none" else 0.0, a.f_local, a.ms, a.entry_delay_ms)
        D = delays_samples(view.L_m, a.v)
        step = max(1, int(round(a.step_ms / 1000 * FS_SIM)))
        frames = np.arange(0, len(X), step)
        A = np.abs(X)
        amax = A.max() or 1.0
        bright = np.clip(1 + np.log10(A / amax + 1e-12) / a.log_range, 0, 1)
        scalp = (pr.K @ X.T).T if (xy is not None) else None
        smax = float(np.abs(scalp).max()) if scalp is not None else 1.0

        Wv = view.W
        iu = np.triu_indices_from(Wv, 1)
        thr = np.quantile(Wv[iu][Wv[iu] > 0], 1 - a.edges) if (Wv[iu] > 0).any() else np.inf
        E = [(i, j) for i, j in zip(*iu) if Wv[i, j] >= thr]

        fig = plt.figure(figsize=(14, 7.5))
        gs = fig.add_gridspec(2, 3, height_ratios=[2.2, 1])
        ax_top, ax_side = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
        ax_sc = fig.add_subplot(gs[0, 2])
        ax_tr = fig.add_subplot(gs[1, :])
        views = [(ax_top, 0, 1, "top view (left = L)"), (ax_side, 1, 2, "side view (front = right)")]
        nodes, flows = [], []
        for ax, i0, i1, title in views:
            ax.add_collection(LineCollection([[C[i, [i0, i1]], C[j, [i0, i1]]] for i, j in E],
                                             colors="#cccccc", linewidths=0.5, zorder=1))
            lc = LineCollection([], linewidths=1.6, zorder=2)
            ax.add_collection(lc)
            sc = ax.scatter(C[:, i0], C[:, i1], s=20, c=np.zeros(len(C)), cmap="inferno", vmin=0, vmax=1,
                            edgecolors=[LOBE_COLOR.get(l, "#777") for l in lobe], linewidths=0.8, zorder=3)
            ax.scatter(C[entry, i0], C[entry, i1], s=140, facecolors="none", edgecolors="cyan", linewidths=1.5, zorder=4)
            ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=9)
            pad = 10
            ax.set_xlim(C[:, i0].min() - pad, C[:, i0].max() + pad)
            ax.set_ylim(C[:, i1].min() - pad, C[:, i1].max() + pad)
            nodes.append(sc); flows.append((lc, i0, i1))

        t_ms = np.arange(len(X)) / FS_SIM * 1000
        for lb, col in LOBE_COLOR.items():
            m = lobe == lb
            if m.any():
                ax_tr.plot(t_ms, A[:, m].sum(1) / amax, color=col, lw=1.4, label=lb)
        ax_tr.set_yscale("log"); ax_tr.set_ylim(10 ** -a.log_range, None)
        ax_tr.set_xlim(0, a.ms); ax_tr.set_xlabel("ms after stimulus"); ax_tr.set_ylabel("activity (sum per lobe)")
        ax_tr.legend(fontsize=7, ncol=5, loc="upper right")
        ax_tr.axvline(a.entry_delay_ms, color="cyan", lw=0.8, ls="--")
        cursor = ax_tr.axvline(0, color="k", lw=1.2)

        sc_art = []
        if scalp is None:
            ax_sc.text(0.5, 0.5, "scalp map needs mne\nand a leadfield in the prior", ha="center", va="center")
            ax_sc.set_axis_off()

        title = fig.suptitle("", fontsize=12)
        cmap = plt.get_cmap("inferno")

        # 프레임 그리기
        def draw(k):
            t = frames[k]
            b = bright[t]
            for sc in nodes:
                sc.set_array(b)
                sc.set_sizes(15 + 260 * b)
            segs, cols = [], []
            for i, j in E:
                f = Wv[i, j] * max(A[t - D[i, j], j] if t >= D[i, j] else 0.0,
                                   A[t - D[j, i], i] if t >= D[j, i] else 0.0)
                if f > 0:
                    s = np.clip(1 + np.log10(f / amax + 1e-12) / a.log_range, 0, 1)
                    if s > 0.05:
                        segs.append((i, j)); cols.append(cmap(0.35 + 0.65 * s)[:3] + (0.25 + 0.75 * s,))
            for lc, i0, i1 in flows:
                lc.set_segments([[C[i, [i0, i1]], C[j, [i0, i1]]] for i, j in segs])
                lc.set_color(cols)
            if scalp is not None:
                for art in sc_art:
                    art.remove()
                sc_art.clear()
                import matplotlib.tri as mtri
                tri = mtri.Triangulation(xy[:, 0], xy[:, 1])
                cs = ax_sc.tricontourf(tri, scalp[t], levels=21, cmap="RdBu_r", vmin=-smax, vmax=smax)
                sc_art.append(cs)
                ax_sc.set_aspect("equal"); ax_sc.set_xticks([]); ax_sc.set_yticks([])
                ax_sc.set_title("scalp (leadfield x activity)", fontsize=9)
            cursor.set_xdata([t_ms[t], t_ms[t]])
            title.set_text(f"{pr.subject}  [{cond}]  entry: {a.entry} at {a.entry_delay_ms:.0f} ms, "
                           f"v = {a.v:g} m/s     t = {t_ms[t]:5.0f} ms")
            return []

        anim = animation.FuncAnimation(fig, draw, frames=len(frames), interval=1000 / a.fps, blit=False)
        out = a.out if len(conds) == 1 else f"{stem}_{cond}{ext}"
        writer = animation.FFMpegWriter(fps=a.fps) if ext.lower() == ".mp4" else animation.PillowWriter(fps=a.fps)
        anim.save(out, writer=writer, dpi=90)
        plt.close(fig)
        print(f"-> {out}  ({len(frames)} 프레임)")


if __name__ == "__main__":
    main()

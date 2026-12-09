"""발표 3.2용 그림: 한 대상자의 실제 파형과 데이터 모델의 예측을 겹쳐 그린다.

사용 (서버, eeg_forecast 폴더에서):
    conda run -n eeg python -m src.fig_pred_example --name ar-learned-task-ft --spatial learned

고르는 방식 (좋은 예만 고르지 않기 위해 규칙으로 정한다):
- 대상자: 평가용 대상자 중 앞에서 --limit명을 채점해 R²가 가운데(중앙값)인 사람. --sub 로 직접 지정 가능.
- 시행: 그 전극에서 오차가 25%, 50%, 75% 순위인 시행 세 개.
- 네 번째 칸은 그 대상자의 전체 시행 평균.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.config import load_config
from src.task_baselines import SubjectAR, load_epochs, load_exclude, resting_segments, scores, take_chunks, zscore
from src.task_train import TaskForecaster, ar_rollout

INK, MODEL, ARC = "#1A1A1A", "#C2410C", "#7A8791"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/task.yaml")
    ap.add_argument("--splits", default="runs_full/splits.json")
    ap.add_argument("--name", required=True, help="runs_task 아래 모델 폴더 이름")
    ap.add_argument("--mode", choices=["ar_residual", "plain"], default="ar_residual")
    ap.add_argument("--spatial", choices=["none", "learned"], default="none")
    ap.add_argument("--fit-sec", type=float, default=60.0)
    ap.add_argument("--order", type=int, default=10)
    ap.add_argument("--reject-z", type=float, default=8.0)
    ap.add_argument("--exclude", default="data_lists/task_exclude.txt")
    ap.add_argument("--limit", type=int, default=40, help="중앙값 대상자를 고를 때 채점할 사람 수")
    ap.add_argument("--sub", help="대상자를 직접 지정 (예: sub-NDAR...)")
    ap.add_argument("--channel", default="E75", help="그릴 전극 (E75 = 뒤통수 가운데, Oz)")
    ap.add_argument("--out", default="fig_pred_example.png")
    args = ap.parse_args()

    cfg = load_config(args.config)
    sf = float(cfg["preprocess"]["sfreq"])
    L, H = 10, 75
    run = Path(cfg["paths"].get("runs_root", "runs_task")) / args.name
    ep_root = Path(cfg["paths"].get("task_epochs_root", "data/task_epochs"))
    prep_npy = Path(cfg["paths"].get("prep_npy", "data/prep_npy"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(run / "best.pt", map_location=device, weights_only=False)
    ch_names = ck["ch_names"]
    model = TaskForecaster(len(ch_names), L, H, mode=args.mode, spatial=args.spatial).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    ci = ch_names.index(args.channel)

    def run_sub(sub):
        x, sfreq, times, ch, d = load_epochs(ep_root / f"{sub}.npz")
        if ch != ch_names:
            return None
        x = zscore(x, d["ch_mean"].astype(np.float32), d["ch_std"].astype(np.float32))
        t_on = int(np.argmin(np.abs(times)))
        x = x[np.abs(x[:, t_on:t_on + L + H, :]).max((1, 2)) <= args.reject_z]
        if len(x) < 8:
            return None
        segs, rch = resting_segments(prep_npy, sub)
        if segs is None or rch != ch:
            return None
        ar = SubjectAR(order=args.order).fit(take_chunks(segs, int(args.fit_sec * sfreq)), H)
        with torch.no_grad():
            ctx = torch.from_numpy(x[:, t_on:t_on + L]).to(device)
            c = torch.from_numpy(ar.A).to(device)[None].expand(len(x), -1, -1)
            m = model(ctx, c).float().cpu().numpy()
            a = ar_rollout(ctx, c, H).cpu().numpy()
        y = x[:, t_on + L:t_on + L + H]
        return dict(x=x, t_on=t_on, m=m, a=a, y=y, r2=scores(m, y)["r2"], r2_ar=scores(a, y)["r2"])

    if args.sub:
        sub, res = args.sub, run_sub(args.sub)
        assert res is not None, f"{args.sub}: 쓸 수 없는 대상자"
    else:
        split = json.loads(Path(args.splits).read_text())
        subs = [s for s in split["test"] if s not in load_exclude(args.exclude) and (ep_root / f"{s}.npz").exists()][:args.limit]
        done = [(s, r) for s in subs if (r := run_sub(s)) is not None]
        done.sort(key=lambda z: z[1]["r2"])
        sub, res = done[len(done) // 2]
        print(f"{len(done)}명 채점, R² 범위 {done[0][1]['r2']:.3f} ~ {done[-1][1]['r2']:.3f}")
    print(f"고른 대상자: {sub}  (시행 {len(res['y'])}개, 신경망 R² {res['r2']:.3f}, AR R² {res['r2_ar']:.3f})")

    x, t_on, m, a, y = res["x"], res["t_on"], res["m"], res["a"], res["y"]
    pre = 25                                                          # 자극 전 100 ms부터 보여 준다
    t_act = (np.arange(-pre, L + H)) * 1000 / sf                      # 실제 파형의 시각 (ms)
    t_pred = (L + np.arange(H)) * 1000 / sf                           # 예측 칸의 시각
    act = x[:, t_on - pre:t_on + L + H, ci]
    err = ((m[:, :, ci] - y[:, :, ci]) ** 2).mean(1)
    order = np.argsort(err)
    picks = [order[int(len(order) * q)] for q in (0.25, 0.5, 0.75)]

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.2), sharex=True)
    panels = [(f"Trial {i + 1}", act[i], m[i, :, ci], a[i, :, ci]) for i in picks]
    panels.append((f"Average of {len(y)} trials", act.mean(0), m[:, :, ci].mean(0), a[:, :, ci].mean(0)))
    yl = float(np.ceil(max(np.abs(p[1]).max() for p in panels[:3]) * 1.05))
    for k, (ax, (title, ya, ym, yar)) in enumerate(zip(axes.ravel(), panels)):
        ax.axvspan(0, L * 1000 / sf, color="#0B6E6E", alpha=0.13, lw=0)
        ax.axvline(0, color=INK, lw=1.0)
        ax.plot(t_act, ya, color=INK, lw=1.6, label="actual")
        ax.plot(t_pred, yar, color=ARC, lw=1.4, ls=(0, (4, 2)), label="AR baseline")
        ax.plot(t_pred, ym, color=MODEL, lw=2.0, label="data model")
        ax.set_title(title, fontsize=13, fontweight="bold", color=INK, loc="left")
        lim = yl if k < 3 else float(np.ceil(np.abs(ya).max() * 1.3 * 10) / 10)
        ax.set_ylim(-lim, lim)
        ax.set_xlim(t_act[0], t_act[-1])
        ax.tick_params(labelsize=10)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if k >= 2:
            ax.set_xlabel("Time from stimulus onset (ms)", fontsize=12)
        if k % 2 == 0:
            ax.set_ylabel("Amplitude (z-score)", fontsize=12)
    axes[0, 0].legend(frameon=False, fontsize=10.5, loc="upper left", ncol=3, bbox_to_anchor=(0, 1.32), columnspacing=1.4)
    axes[0, 0].text(L * 500 / sf, -yl * 0.92, "input", ha="center", va="bottom", fontsize=10.5, color="#0B6E6E")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(args.out, dpi=300, facecolor="white")
    print(f"saved {args.out}  (전극 {args.channel}, 시행 번호 {[int(i) for i in picks]})")


if __name__ == "__main__":
    main()

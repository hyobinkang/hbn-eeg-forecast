"""저장된 신경망을 과제 에포크(test)에서 더 자세히 채점한다. 학습은 하지 않는다.

task_train의 채점은 "129개 전극 × 300 ms 전체 평균" 하나뿐이라, 자극 반응이 몰려 있는 곳의 성능이 평균에 묻힌다.
여기서는 같은 예측을 세 가지로 나눠 본다.
  1. 구간·전극별 R²   : 전체 / 앞 구간(40–150 ms) / 뒤 구간(150–300 ms)  ×  전체 전극 / 후두부 전극
  2. 주파수별         : 예측 오차를 주파수 성분으로 나눈 R², 예측의 세기 ÷ 실제의 세기 (1보다 작으면 예측이 뭉개진 것)
  3. 25 Hz 확인       : 자극이 25 Hz로 깜빡이는 자극이면 평균 반응에 25 Hz 성분이 있어야 함

방법(키): model 신경망 / ar 대상자별 AR / erp_loo 그 사람의 다른 에포크 평균 / model_erp 신경망 + 그 사람의 평균 오차

사용:
    python -m src.task_eval_detail --name ar-learned-task-ft --spatial learned
    python -m src.task_eval_detail --name plain-learned-clean --mode plain --spatial learned
결과: runs_task/<name>/detail.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.config import load_config
from src.task_baselines import SubjectAR, load_epochs, load_exclude, resting_segments, scores, take_chunks, zscore
from src.task_train import TaskForecaster, ar_rollout

# GSN-HydroCel-129에서 Oz(E75) 주변의 후두·두정후두 전극 (O1=E70, O2=E83, POz=E72, PO7=E65, PO8=E90 포함)
OCCIPITAL = ["E65", "E66", "E69", "E70", "E71", "E72", "E74", "E75", "E76", "E81", "E82", "E83", "E84", "E89", "E90"]
METHODS = ("model", "ar", "erp_loo", "model_erp")


def loo(e):
    return (e.sum(0, keepdims=True) - e) / max(len(e) - 1, 1)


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
    ap.add_argument("--limit", type=int)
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
    occ = [ch_names.index(c) for c in OCCIPITAL if c in ch_names]
    allc = list(range(len(ch_names)))

    t_ms = L * 1000 / sf + (np.arange(H) + 1) * 1000 / sf           # 각 예측 칸의 자극 후 시각(ms)
    wins = {"전체 40-340ms": np.arange(H), "앞 40-150ms": np.where(t_ms <= 150)[0], "뒤 150-300ms": np.where((t_ms > 150) & (t_ms <= 300))[0]}
    sets = {"전체 전극": allc, f"후두부 {len(occ)}개": occ}
    freqs = np.fft.rfftfreq(H, 1 / sf)
    keep_f = freqs <= 46
    NW = 100                                                         # 25 Hz 확인용 창: 자극 후 100–500 ms (100칸 → 2.5 Hz 간격, 10번째 칸 = 25 Hz)
    f25 = np.fft.rfftfreq(NW, 1 / sf)
    i25, near = int(np.argmin(np.abs(f25 - 25))), [int(np.argmin(np.abs(f25 - f))) for f in (20, 22.5, 27.5, 30)]

    split = json.loads(Path(args.splits).read_text())
    subs = [s for s in split["test"] if s not in load_exclude(args.exclude) and (ep_root / f"{s}.npz").exists()]
    if args.limit:
        subs = subs[:args.limit]
    R = {m: {w: {s: [] for s in sets} for w in wins} for m in METHODS}
    F_err = {m: [] for m in METHODS}
    F_pow = {m: [] for m in METHODS}
    F_y = []
    ssvep_erp, ssvep_trial, n_used = [], [], 0
    with torch.no_grad():
        for sub in subs:
            x, sfreq, times, ch, d = load_epochs(ep_root / f"{sub}.npz")
            if ch != ch_names:
                continue
            x = zscore(x, d["ch_mean"].astype(np.float32), d["ch_std"].astype(np.float32))
            t_on = int(np.argmin(np.abs(times)))
            x = x[np.abs(x[:, t_on:t_on + L + H, :]).max((1, 2)) <= args.reject_z]
            if len(x) < 2:
                continue
            segs, rch = resting_segments(prep_npy, sub)
            if segs is None or rch != ch:
                continue
            ar = SubjectAR(order=args.order).fit(take_chunks(segs, int(args.fit_sec * sfreq)), H)
            ctx = torch.from_numpy(x[:, t_on:t_on + L]).to(device)
            y = x[:, t_on + L:t_on + L + H]
            c = torch.from_numpy(ar.A).to(device)[None].expand(len(x), -1, -1)
            m = model(ctx, c).float().cpu().numpy()
            a = ar_rollout(ctx, c, H).cpu().numpy()
            P = {"model": m, "ar": a, "erp_loo": loo(y), "model_erp": m + loo(y - m)}
            for k, p in P.items():
                for w, ti in wins.items():
                    for s, ci in sets.items():
                        R[k][w][s].append(scores(p[:, ti][:, :, ci], y[:, ti][:, :, ci])["r2"])
            # 주파수별: 75칸을 그대로 FFT (파스발 정리에 따라 시간 영역 오차가 주파수 칸별로 나뉨)
            Y = np.abs(np.fft.rfft(y, axis=1)) ** 2
            F_y.append(Y.mean((0, 2)))
            for k, p in P.items():
                F_err[k].append((np.abs(np.fft.rfft(p - y, axis=1)) ** 2).mean((0, 2)))
                F_pow[k].append((np.abs(np.fft.rfft(p, axis=1)) ** 2).mean((0, 2)))
            # 25 Hz: 후두부 전극, 자극 후 100–500 ms
            seg = x[:, t_on + 25:t_on + 25 + NW][:, :, occ]
            if seg.shape[1] == NW:
                seg = seg - seg.mean(1, keepdims=True)
                pe = (np.abs(np.fft.rfft(seg.mean(0), axis=0)) ** 2).mean(1)            # 평균 반응의 스펙트럼
                pt = (np.abs(np.fft.rfft(seg, axis=1)) ** 2).mean((0, 2))               # 단일 시행 스펙트럼의 평균
                ssvep_erp.append(pe[i25] / np.mean(pe[near]))
                ssvep_trial.append(pt[i25] / np.mean(pt[near]))
            n_used += 1

    out = {"name": args.name, "mode": args.mode, "spatial": args.spatial, "n_subjects": n_used, "occipital": [ch_names[i] for i in occ],
           "r2": {m: {w: {s: float(np.mean(v)) for s, v in R[m][w].items()} for w in wins} for m in METHODS}}
    Fy = np.stack(F_y)
    out["freq_hz"] = freqs[keep_f].round(1).tolist()
    out["freq_share_of_variance"] = (Fy.mean(0) / Fy.mean(0).sum())[keep_f].round(4).tolist()
    out["freq_r2"] = {m: (1 - np.stack(F_err[m]) / Fy).mean(0)[keep_f].round(3).tolist() for m in METHODS}
    out["freq_power_ratio"] = {m: (np.stack(F_pow[m]) / Fy).mean(0)[keep_f].round(3).tolist() for m in METHODS}
    se, st = np.array(ssvep_erp), np.array(ssvep_trial)
    out["ssvep_25hz"] = {"erp_ratio_median": float(np.median(se)), "erp_ratio_frac_gt2": float((se > 2).mean()),
                         "single_trial_ratio_median": float(np.median(st))}
    (run / "detail.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))

    lab = {"model": "신경망", "ar": "AR", "erp_loo": "ERP 평균", "model_erp": "신경망 + 평균 반응"}
    print(f"\n[{args.name}] {n_used}명.  후두부 전극: {', '.join(out['occipital'])}")
    print("\n1. 구간·전극별 R² (대상자 평균)")
    print(f"{'':22s}" + "".join(f"{w + ' / ' + s:>30s}" for w in wins for s in sets))
    for m in METHODS:
        print(f"{lab[m]:22s}" + "".join(f"{out['r2'][m][w][s]:>30.3f}" for w in wins for s in sets))
    print("\n2. 주파수별 (75칸 = 300 ms 창, 3.3 Hz 간격)")
    print(f"{'Hz':>6}{'분산 몫':>8}" + "".join(f"{'R² ' + lab[m]:>16s}" for m in METHODS) + "".join(f"{'세기비 ' + lab[m]:>18s}" for m in ("model", "ar")))
    for i, f in enumerate(out["freq_hz"]):
        print(f"{f:>6.1f}{out['freq_share_of_variance'][i]:>8.3f}" + "".join(f"{out['freq_r2'][m][i]:>16.3f}" for m in METHODS)
              + "".join(f"{out['freq_power_ratio'][m][i]:>18.3f}" for m in ("model", "ar")))
    s = out["ssvep_25hz"]
    print(f"\n3. 25 Hz 확인 (후두부, 자극 후 100–500 ms): 평균 반응에서 25 Hz 세기 ÷ 주변(20, 22.5, 27.5, 30 Hz) = 중앙값 {s['erp_ratio_median']:.2f}배, "
          f"2배 넘는 대상자 {s['erp_ratio_frac_gt2'] * 100:.0f}%.  단일 시행 기준 {s['single_trial_ratio_median']:.2f}배")
    print(f"→ {run}/detail.json")


if __name__ == "__main__":
    main()

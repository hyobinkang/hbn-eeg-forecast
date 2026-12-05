"""20 Hz 기기 잡음 점검. 사람마다 "20 Hz의 세기가 주변 주파수(14–17, 23–26 Hz)의 몇 배인가"를 계산한다.

배경: 일부 기록에 정확히 20 Hz의 좁고 큰 봉우리가 있다(뇌 리듬이 아니라 장비에서 온 신호로 판단).
      일정한 진동은 예측하기 쉬워서 예측 점수를 부풀리므로, 해당 기록은 평가·학습에서 제외한다.

    python scripts/check_20hz.py --task     # 과제 에포크 → data_lists/task_20hz.csv, task_exclude.txt
    python scripts/check_20hz.py --rest     # 휴지기 변환본 → data_lists/rest_20hz.csv, rest_exclude.txt
기준(--thr, 기본 5배)을 넘는 사람이 제외 목록에 들어간다. 제외 목록은 task_baselines / task_train / task_linear 가 자동으로 읽는다.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.task_baselines import resting_segments  # noqa: E402

N = 250                                  # 1초 창 → 주파수 칸 간격 1 Hz, 칸 20 = 20 Hz
NEAR = [14, 15, 16, 17, 23, 24, 25, 26]


def ratio_from_windows(w):
    """w: (창 수, N, 전극) z-score → 20 Hz 세기 / 주변 주파수 세기의 중앙값."""
    P = (np.abs(np.fft.rfft(w, axis=1)) ** 2).mean((0, 2))
    return float(P[20] / np.median(P[NEAR]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", action="store_true")
    ap.add_argument("--rest", action="store_true")
    ap.add_argument("--thr", type=float, default=5.0)
    ap.add_argument("--epochs-root", default="data/task_epochs")
    ap.add_argument("--prep-npy", default="data/prep_npy")
    ap.add_argument("--tag", help="과제 점검 결과 파일 이름 앞부분 (기본 task). 학습용 에포크: --task --epochs-root data/task_epochs_train --tag tasktrain")
    args = ap.parse_args()
    for kind in (["task"] if args.task else []) + (["rest"] if args.rest else []):
        res = {}
        if kind == "task":
            files = sorted(Path(args.epochs_root).glob("sub-*.npz"))
            for f in files:
                d = np.load(f)
                z = (d["epochs"] - d["ch_mean"][None, :, None]) / d["ch_std"][None, :, None]
                z = z.transpose(0, 2, 1)                       # (에포크, 시간 175, 전극)
                pad = np.zeros((z.shape[0], N, z.shape[2]), np.float32)
                pad[:, :z.shape[1]] = z - z.mean(1, keepdims=True)     # 175칸을 250칸으로 0 채움
                res[f.stem] = ratio_from_windows(pad)
        else:
            subs = sorted(p.name[:-len(".meta.npz")] for p in Path(args.prep_npy).glob("sub-*.meta.npz"))
            for i, sub in enumerate(subs):
                segs, _ = resting_segments(args.prep_npy, sub)
                if segs is None:
                    continue
                w = [s[k:k + N] for s in segs for k in range(0, len(s) - N + 1, N)]
                if not w:
                    continue
                res[sub] = ratio_from_windows(np.stack(w))
                if (i + 1) % 200 == 0:
                    print(f"  휴지기 {i + 1}/{len(subs)}", flush=True)
        out = Path("data_lists")
        out.mkdir(exist_ok=True)
        label = kind
        if kind == "task" and args.tag:
            kind = args.tag
        nan = sorted(s_ for s_, v_ in res.items() if not np.isfinite(v_))      # 계산 불가(값이 깨진 기록)
        res = {s_: v_ for s_, v_ in res.items() if np.isfinite(v_)}
        rows = sorted(res.items(), key=lambda kv: -kv[1])
        with open(out / f"{kind}_20hz.csv", "w", newline="") as fh:
            wr = csv.writer(fh); wr.writerow(["subject", "ratio_20hz"]); wr.writerows((s, round(v, 2)) for s, v in rows)
        bad = [(s, v) for s, v in rows if v > args.thr]
        with open(out / f"{kind}_exclude.txt", "w") as fh:
            fh.write(f"# 20 Hz 기기 잡음: 20 Hz 세기가 주변 주파수의 {args.thr:g}배 초과 (scripts/check_20hz.py --{label})\n")
            for s, v in bad:
                fh.write(f"{s}  # {v:.0f}배\n")
        v = np.array([x for _, x in rows])
        name = "과제" if label == "task" else "휴지기"
        print(f"[{name}] {len(v)}명  중앙값 {np.median(v):.2f}배   2배 초과 {int((v > 2).sum())}명, {args.thr:g}배 초과 {len(bad)}명, 10배 초과 {int((v > 10).sum())}명")
        print("  상위 8명:", ", ".join(f"{s[4:]} {x:.1f}" for s, x in rows[:8]))
        if nan:
            print(f"  계산 불가 {len(nan)}명 (신호에 NaN/inf): {', '.join(x[4:] for x in nan[:10])}")
        print(f"  → data_lists/{kind}_20hz.csv, data_lists/{kind}_exclude.txt ({len(bad)}명)", flush=True)


if __name__ == "__main__":
    main()

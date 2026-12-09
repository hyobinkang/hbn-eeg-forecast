"""저장된 데이터 모델의 예측 파형을 대상자별 파일로 저장한다 (학습 없음).

사용 (서버, eeg_forecast 폴더에서):
    conda run -n eeg python -m src.dump_predictions --name ar-learned-task-ft --spatial learned
    # 일부 대상자만: --subs-file ids.txt  (한 줄에 ID 하나, 'sub-'는 있어도 없어도 됨)

출력: data/pred_dump/<모델 이름>/<대상자>.npz
    (--channels-first 를 붙이면 아래 배열이 모두 (시행, 129, 시간) 순서로 저장된다. 파일 안의 axes 에 순서가 적혀 있다)
    y        (시행, 75, 129)  실제 파형, 자극 후 40~336 ms
    model    (시행, 75, 129)  데이터 모델(신경망)의 예측
    ar       (시행, 75, 129)  AR(10) 기준선의 예측
    ctx      (시행, 10, 129)  입력으로 쓴 자극 후 0~40 ms
    pre      (시행, 25, 129)  자극 전 100 ms (그림용)
    keep_idx (시행,)          원래 에포크 파일에서 몇 번째 시행인지 (잡음 시행 제외 후 남은 것)
    ch_names, t_ms(예측 칸의 자극 후 시각), r2_model, r2_ar
값은 모두 평가에 쓴 것과 같은 전극별 z-score 단위이고, 채점 코드와 같은 순서로 계산한다.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.config import load_config
from src.task_baselines import SubjectAR, load_epochs, load_exclude, resting_segments, scores, take_chunks, zscore
from src.task_train import TaskForecaster, ar_rollout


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
    ap.add_argument("--subs-file", help="이 파일에 적힌 대상자만 (없으면 평가용 대상자 전체)")
    ap.add_argument("--out-root", default="data/pred_dump")
    ap.add_argument("--float16", action="store_true", help="용량을 절반으로 (그림·시연용으로 충분)")
    ap.add_argument("--channels-first", action="store_true", help="축 순서를 (시행, 전극 129, 시간)으로 저장. 기본은 (시행, 시간, 전극)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    sf = float(cfg["preprocess"]["sfreq"])
    L, H, PRE = 10, 75, 25
    run = Path(cfg["paths"].get("runs_root", "runs_task")) / args.name
    ep_root = Path(cfg["paths"].get("task_epochs_root", "data/task_epochs"))
    prep_npy = Path(cfg["paths"].get("prep_npy", "data/prep_npy"))
    out = Path(args.out_root) / args.name
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(run / "best.pt", map_location=device, weights_only=False)
    ch_names = ck["ch_names"]
    model = TaskForecaster(len(ch_names), L, H, mode=args.mode, spatial=args.spatial).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    split = json.loads(Path(args.splits).read_text())
    excl = load_exclude(args.exclude)
    subs = [s for s in split["test"] if s not in excl and (ep_root / f"{s}.npz").exists()]
    if args.subs_file:
        want = {("sub-" + w if not w.startswith("sub-") else w) for w in Path(args.subs_file).read_text().split()}
        missing = sorted(want - set(subs))
        subs = [s for s in subs if s in want]
        print(f"요청 {len(want)}명 중 평가용 대상자에 있는 사람 {len(subs)}명" + (f", 없는 사람: {missing}" if missing else ""))
    dt = np.float16 if args.float16 else np.float32
    t_ms = (L + np.arange(H)) * 1000 / sf
    rows = []
    with torch.no_grad():
        for sub in subs:
            x, sfreq, times, ch, d = load_epochs(ep_root / f"{sub}.npz")
            if ch != ch_names:
                print(f"{sub}: 전극 순서가 달라 건너뜀"); continue
            x = zscore(x, d["ch_mean"].astype(np.float32), d["ch_std"].astype(np.float32))
            t_on = int(np.argmin(np.abs(times)))
            keep = np.where(np.abs(x[:, t_on:t_on + L + H, :]).max((1, 2)) <= args.reject_z)[0]
            x = x[keep]
            if len(x) < 2:
                print(f"{sub}: 남은 시행이 2개 미만이라 건너뜀"); continue
            segs, rch = resting_segments(prep_npy, sub)
            if segs is None or rch != ch:
                print(f"{sub}: 휴지기 기록이 없어 건너뜀"); continue
            ar = SubjectAR(order=args.order).fit(take_chunks(segs, int(args.fit_sec * sfreq)), H)
            ctx = torch.from_numpy(x[:, t_on:t_on + L]).to(device)
            c = torch.from_numpy(ar.A).to(device)[None].expand(len(x), -1, -1)
            m = model(ctx, c).float().cpu().numpy()
            a = ar_rollout(ctx, c, H).cpu().numpy()
            y = x[:, t_on + L:t_on + L + H]
            r2m, r2a = scores(m, y)["r2"], scores(a, y)["r2"]
            ax = (lambda v: np.ascontiguousarray(v.transpose(0, 2, 1))) if args.channels_first else (lambda v: v)
            np.savez_compressed(out / f"{sub}.npz", y=ax(y).astype(dt), model=ax(m).astype(dt), ar=ax(a).astype(dt),
                                ctx=ax(x[:, t_on:t_on + L]).astype(dt), pre=ax(x[:, t_on - PRE:t_on]).astype(dt),
                                axes=np.array("trial,channel,time" if args.channels_first else "trial,time,channel"),
                                keep_idx=keep.astype(np.int32), ch_names=np.array(ch_names), t_ms=t_ms,
                                r2_model=np.float64(r2m), r2_ar=np.float64(r2a))
            rows.append((sub, len(x), r2m, r2a))
            print(f"{sub}: 시행 {len(x)}개, 신경망 R² {r2m:.3f}, AR R² {r2a:.3f}", flush=True)
    if rows:
        (out / "summary.csv").write_text("subject,n_trials,r2_model,r2_ar\n" + "\n".join(f"{s},{n},{a:.6f},{b:.6f}" for s, n, a, b in rows) + "\n")
        print(f"\n{len(rows)}명 저장 → {out}/   평균 R²: 신경망 {np.mean([r[2] for r in rows]):.4f}, AR {np.mean([r[3] for r in rows]):.4f}")


if __name__ == "__main__":
    main()

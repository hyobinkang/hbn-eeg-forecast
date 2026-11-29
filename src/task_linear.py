"""신경망의 개선이 '신경망이라서'인지 '여러 사람 데이터로 배워서'인지 가리는 확인.

신경망(src.task_train)과 똑같은 학습 문제(휴지기 창 모음), 똑같은 입력, 똑같은 채점을 쓰되
모델만 가장 단순한 선형 계산식으로 바꾼다. 모든 전극이 같은 계산식을 쓰는 것도 신경망과 같다.

- linear_on_ar : 입력 (10칸 + AR 예측 75칸) → AR 예측에 더할 수정량 75칸.  신경망(ar_residual)의 선형 판.
- linear_direct: 입력 10칸 → 75칸을 바로.                                   신경망(plain)의 선형 판.

읽는 법: linear_on_ar 가 신경망 점수에 가까우면 → 개선의 대부분은 '여러 사람 데이터 + 선형 보정'으로 설명됨.
         한참 못 미치면 → 신경망의 비선형 구조가 기여한 것.

사용 (task_train 을 같은 설정으로 먼저 돌려 창 모음이 저장돼 있어야 빠름):
    python -m src.task_linear --config configs/task.yaml
    python -m src.task_linear --config configs/task.yaml --cond eyes_open
결과: runs_task/linear-<cond>/metrics.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.config import load_config
from src.task_baselines import SubjectAR, load_epochs, load_exclude, resting_segments, scores, take_chunks, zscore
from src.task_train import ar_rollout, batches, build_resting_cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/task.yaml")
    ap.add_argument("--splits", default="runs_full/splits.json")
    ap.add_argument("--cond", choices=["all", "eyes_open", "eyes_closed"], default="all")
    ap.add_argument("--context-ms", type=float, default=40.0)
    ap.add_argument("--horizon-ms", type=float, default=300.0)
    ap.add_argument("--fit-sec", type=float, default=60.0)
    ap.add_argument("--order", type=int, default=10)
    ap.add_argument("--windows-per-subject", type=int, default=150)
    ap.add_argument("--max-subjects", type=int)
    ap.add_argument("--test-limit", type=int)
    ap.add_argument("--ridge", type=float, default=1e-3, help="상대 ridge (XtX 대각 평균의 배수)")
    ap.add_argument("--reject-z", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude", default="data_lists/task_exclude.txt")
    ap.add_argument("--exclude-rest", default="data_lists/rest_exclude.txt")
    args = ap.parse_args()

    cfg = load_config(args.config)
    sf = cfg["preprocess"]["sfreq"]
    L, H = int(round(args.context_ms / 1000 * sf)), int(round(args.horizon_ms / 1000 * sf))
    cond = None if args.cond == "all" else args.cond
    prep_npy = Path(cfg["paths"].get("prep_npy", "data/prep_npy"))
    ep_root = Path(cfg["paths"].get("task_epochs_root", "data/task_epochs"))
    run = Path(cfg["paths"].get("runs_root", "runs_task")) / f"linear-{args.cond}"
    run.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    split = json.loads(Path(args.splits).read_text())
    ex_task, ex_rest = load_exclude(args.exclude), load_exclude(args.exclude_rest)
    tr_subs = [x for x in split["train"] if x not in ex_rest]
    tr_subs = tr_subs[:args.max_subjects] if args.max_subjects else tr_subs
    X, sid, coef, _, ch_names = build_resting_cache(
        prep_npy, tr_subs, L, H, args.order, args.fit_sec, args.windows_per_subject, args.seed,
        "train", Path("data/cache_task_train"), cond)
    print(f"device={device}  휴지기 구간={args.cond}  학습 창 {len(X)}개 × 전극 {X.shape[2]}개", flush=True)

    # ---- 정규방정식 누적: 창 × 전극의 모든 (입력, 정답) 쌍. 전극 구분 없이 하나의 계산식.
    D1, D2 = L + H + 1, L + 1
    G1 = torch.zeros(D1, D1, dtype=torch.float64, device=device); B1 = torch.zeros(D1, H, dtype=torch.float64, device=device)
    G2 = torch.zeros(D2, D2, dtype=torch.float64, device=device); B2 = torch.zeros(D2, H, dtype=torch.float64, device=device)
    coef_t = torch.from_numpy(coef).to(device)
    for ix in batches(len(X), 512, False, None):
        x = torch.from_numpy(X[ix].astype(np.float32)).to(device)
        c = coef_t[torch.from_numpy(sid[ix]).long().to(device)]
        ctx, y = x[:, :L], x[:, L:]
        ar = ar_rollout(ctx, c, H)
        to_rows = lambda a: a.permute(0, 2, 1).reshape(-1, a.shape[1]).double()      # (B*C, 시간)
        one = torch.ones(len(ix) * x.shape[2], 1, dtype=torch.float64, device=device)
        f1 = torch.cat([to_rows(ctx), to_rows(ar), one], 1)       # linear_on_ar: 정답은 (y - ar)
        f2 = torch.cat([to_rows(ctx), one], 1)                    # linear_direct: 정답은 y
        G1 += f1.T @ f1; B1 += f1.T @ to_rows(y - ar)
        G2 += f2.T @ f2; B2 += f2.T @ to_rows(y)
    solve = lambda G, B: torch.linalg.solve(G + args.ridge * G.diagonal().mean() * torch.eye(len(G), dtype=torch.float64, device=device), B).float()
    W1, W2 = solve(G1, B1), solve(G2, B2)                          # (D1, H), (D2, H)

    # ---- 과제 에포크(test)에서 채점: task_train.test_on_task 와 같은 절차
    files = [ep_root / f"{s}.npz" for s in split["test"] if s not in ex_task and (ep_root / f"{s}.npz").exists()]
    if args.test_limit:
        files = files[:args.test_limit]
    rows = []
    for f in files:
        sub = f.stem
        x, sfreq, times, ch, d = load_epochs(f)
        if ch != ch_names:
            continue
        x = zscore(x, d["ch_mean"].astype(np.float32), d["ch_std"].astype(np.float32))
        t_on = int(np.argmin(np.abs(times)))
        if args.reject_z > 0:
            x = x[np.abs(x[:, t_on:t_on + L + H, :]).max((1, 2)) <= args.reject_z]
        if len(x) < 2:
            continue
        segs, rch = resting_segments(prep_npy, sub, cond)
        if segs is None or rch != ch:
            continue
        a = SubjectAR(order=args.order).fit(take_chunks(segs, int(args.fit_sec * sfreq)), H)
        ctx = torch.from_numpy(x[:, t_on:t_on + L]).to(device)
        y = x[:, t_on + L:t_on + L + H]
        c = torch.from_numpy(a.A).to(device)[None].expand(len(x), -1, -1)
        ar = ar_rollout(ctx, c, H)
        n, C = ctx.shape[0], ctx.shape[2]
        rows_ = lambda t: t.permute(0, 2, 1).reshape(n * C, -1)
        back = lambda t: t.reshape(n, C, H).permute(0, 2, 1)
        one = torch.ones(n * C, 1, device=device)
        p1 = ar + back(torch.cat([rows_(ctx), rows_(ar), one], 1) @ W1)
        p2 = back(torch.cat([rows_(ctx), one], 1) @ W2)
        row = {"subject": sub}
        for k, p in (("linear_on_ar", p1), ("linear_direct", p2), ("ar", ar)):
            sc = scores(p.cpu().numpy(), y)
            row[f"{k}_r2"], row[f"{k}_steps"] = sc["r2"], sc["r2_per_step"]
        rows.append(row)

    summ = {"n_subjects": len(rows), "cond": args.cond, "train_windows": int(len(X)), "methods": {}}
    idx = [0, 4, 14, 24, 39, 54, 74]
    t_ms = [int(args.context_ms + (i + 1) * 1000 / sf) for i in idx]
    label = {"linear_on_ar": "선형 보정 (AR 위에)", "linear_direct": "선형 직접 (10칸→75칸)", "ar": f"AR({args.order}) {int(args.fit_sec)}초"}
    print(f"\n[test, 과제 에포크] {len(rows)}명   (신경망과 같은 학습 문제·같은 채점, 모델만 선형)")
    print(f"{'':24s}{'R² mean':>9}{'±sd':>8}{'median':>9}   시점별 R² (자극 후 {t_ms} ms)")
    for k in ("linear_on_ar", "linear_direct", "ar"):
        r2 = np.array([r[f"{k}_r2"] for r in rows]); st = np.array([r[f"{k}_steps"] for r in rows]).mean(0)
        summ["methods"][k] = {"r2_mean": float(r2.mean()), "r2_std": float(r2.std()), "r2_median": float(np.median(r2)),
                              "r2_per_step_mean": st.round(4).tolist()}
        print(f"{label[k]:24s}{r2.mean():>9.3f}{r2.std():>8.3f}{np.median(r2):>9.3f}   {[round(float(st[i]), 3) for i in idx]}")
    nn_dir = Path(cfg["paths"].get("runs_root", "runs_task")) / ("ar_residual-none" + ("" if cond is None else f"-{cond}"))
    if (nn_dir / "metrics.json").exists():
        m = json.loads((nn_dir / "metrics.json").read_text())["methods"]["model"]
        print(f"{'(참고) 신경망 ar_residual':24s}{m['r2_mean']:>9.3f}{m['r2_std']:>8.3f}{m['r2_median']:>9.3f}   "
              f"{[round(m['r2_per_step_mean'][i], 3) for i in idx]}")
    (run / "metrics.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False))
    import csv
    with open(run / "per_subject.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["subject", "linear_on_ar_r2", "linear_direct_r2", "ar_r2"], extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    print(f"→ {run}/metrics.json")


if __name__ == "__main__":
    main()

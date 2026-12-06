"""자극 직후 예측용 신경망: 휴지기로 학습 → 과제 에포크(test 사람)에서 채점.

무엇을 하나
- 문제: 입력 40 ms(10칸) → 이후 300 ms(75칸). src.task_baselines와 같은 구간·같은 채점.
- 학습 재료 (--train-data)
      rest (기본): train 분할 사람들의 "휴지기" 변환본(data/prep_npy). 과제 데이터는 학습에 쓰지 않는다.
      task       : train 분할 사람들의 "과제 에포크"(data/task_epochs_train). 자극 직후 85칸을 그대로 학습 문제로 쓴다.
                   검증(학습 중단 시점)도 val 분할 사람들의 과제 에포크로 한다.
      --init 으로 휴지기로 학습한 best.pt를 주면 거기서 출발해 과제 에포크로 이어서 학습한다.
- 채점: test 분할 사람들의 과제 에포크(data/task_epochs). 기준선(AR)과 같은 에포크, 같은 지표.

모델 (--mode)
- ar_residual (기본): 예측 = [그 사람의 AR이 이어 그린 선] + [신경망이 덧붙이는 수정]
      AR 계수는 그 사람 휴지기 앞 N초(--fit-sec)로 맞춘다 → 사람별 리듬 정보.
      신경망은 (입력 10칸 + AR 예측 75칸)을 보고 수정량 75칸을 낸다.
      출력층을 0으로 시작하므로 학습 전에는 AR과 정확히 같다(최소한 AR에서 출발).
- plain: 입력 10칸만 보고 75칸을 바로 낸다(사람별 정보 없음). 비교용.

신경망 몸통은 src.model.EEGForecaster 그대로 (전극별 1D conv → [전극끼리 섞기] → GRU → 선형층).
전극끼리 섞기(--spatial): none | learned.  (gcn + 구조 행렬은 팀원 결합 단계)

사용:
    python -m src.task_train --config configs/task.yaml                       # ar_residual, spatial none
    python -m src.task_train --config configs/task.yaml --mode plain
    python -m src.task_train --config configs/task.yaml --max-subjects 30 --epochs 2   # 빠른 확인
    python -m src.task_train --config configs/task.yaml --train-data task --name ar-task               # 과제 에포크로 처음부터
    python -m src.task_train --config configs/task.yaml --train-data task --init runs_task/ar_residual-none/best.pt --name ar-task-ft
결과: runs_task/<이름>/ metrics.json, per_subject.csv, log.csv, best.pt
      휴지기 창 모음은 data/cache_task_train/ 에 저장해 두고 다음 실행에서 재사용.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.config import load_config
from src.model import EEGForecaster
from src.task_baselines import SubjectAR, load_epochs, load_exclude, resting_segments, scores, take_chunks, zscore


# ---------------------------------------------------------------- AR을 torch로 이어 그리기
@torch.no_grad()
def ar_rollout(ctx, coef, horizon, clip=10.0):
    """ctx (B, L, C), coef (B, C, p+1; 최근 lag 먼저, 마지막이 절편) → (B, horizon, C)."""
    p = coef.shape[2] - 1
    w = coef[:, :, :p].permute(0, 2, 1)          # (B, p, C)
    b = coef[:, :, p]                            # (B, C)
    hist = ctx[:, -p:, :]
    outs = []
    for _ in range(horizon):
        nxt = (hist.flip(1) * w).sum(1) + b
        nxt = nxt.clamp(-clip, clip)
        outs.append(nxt)
        hist = torch.cat([hist[:, 1:], nxt[:, None]], dim=1)
    return torch.stack(outs, dim=1)


class TaskForecaster(torch.nn.Module):
    """mode='ar_residual': AR 예측 + 신경망 수정.  mode='plain': 신경망만."""

    def __init__(self, n_nodes, context, horizon, mode="ar_residual", spatial="none",
                 feat=32, gru_hidden=64, dropout=0.1):
        super().__init__()
        self.mode, self.context, self.horizon = mode, context, horizon
        if mode == "ar_residual":      # 입력 길이 = context + horizon (85칸) → 길이를 1/4로 줄여도 충분
            self.net = EEGForecaster(n_nodes, horizon, feat=feat, conv_layers=2, conv_stride=2, kernel=7,
                                     gru_hidden=gru_hidden, spatial=spatial, dropout=dropout, residual=False)
        else:                          # 입력 10칸뿐 → 길이를 줄이지 않고 좁은 폭으로 훑음
            self.net = EEGForecaster(n_nodes, horizon, feat=feat, conv_layers=2, conv_stride=1, kernel=3,
                                     gru_hidden=gru_hidden, spatial=spatial, dropout=dropout, residual=False)
        torch.nn.init.zeros_(self.net.head.weight)   # 처음엔 수정량 0 → ar_residual은 AR과 동일, plain은 0 예측
        torch.nn.init.zeros_(self.net.head.bias)

    def forward(self, ctx, coef=None, adj=None):
        if self.mode == "ar_residual":
            ar = ar_rollout(ctx, coef, self.horizon)
            return ar + self.net(torch.cat([ctx, ar], dim=1), adj)
        return self.net(ctx, adj)


# ---------------------------------------------------------------- 휴지기 → 학습용 창 모음
def build_resting_cache(prep_npy, subjects, L, H, order, fit_sec, n_per_sub, seed, tag, cache_dir, cond=None):
    """사람마다: 휴지기 앞 fit_sec초로 AR 적합, 그 '뒤' 구간에서 길이 L+H 창을 n_per_sub개 무작위 추출.

    AR을 맞춘 구간과 창을 뽑는 구간을 나누는 이유: 같은 구간이면 AR이 실제보다 잘 맞는 것처럼 보여서
    신경망이 "AR은 고칠 게 없다"고 잘못 배운다. (뒤 구간이 모자란 사람은 전체에서 뽑는다.)
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    f = cache_dir / f"{tag}_n{len(subjects)}_L{L}_H{H}_p{order}_fit{int(fit_sec)}s_k{n_per_sub}_s{seed}_{cond or 'all'}.npz"
    if f.exists():
        d = np.load(f, allow_pickle=True)
        print(f"  {tag}: 저장된 창 모음 사용 ({f.name}, 창 {len(d['X'])}개)", flush=True)
        return d["X"], d["sid"], d["coef"], [str(s) for s in d["subs"]], [str(c) for c in d["ch_names"]]
    rng = np.random.default_rng(seed)
    W = L + H
    X, sid, coefs, subs, ch_names = [], [], [], [], None
    t0 = time.time()
    for i, sub in enumerate(subjects):
        segs, ch = resting_segments(prep_npy, sub, cond)
        if segs is None:
            continue
        if ch_names is None:
            ch_names = ch
        elif ch != ch_names:
            continue
        sf_fit = int(fit_sec * 250)
        try:
            ar = SubjectAR(order=order).fit(take_chunks(segs, sf_fit), H)
        except Exception:
            continue
        # AR 적합에 쓴 앞부분을 잘라낸 나머지 구간
        rest, used = [], 0
        for s in segs:
            k = min(max(sf_fit - used, 0), len(s))
            if len(s) - k >= W:
                rest.append(s[k:])
            used += len(s)
        pool = rest if sum(len(s) - W + 1 for s in rest) >= n_per_sub else [s for s in segs if len(s) >= W]
        starts = [(j, t) for j, s in enumerate(pool) for t in range(0, len(s) - W + 1, 5)]
        if not starts:
            continue
        pick = rng.permutation(len(starts))
        got = 0
        for q in pick:
            j, t = starts[q]
            w = pool[j][t:t + W]
            if np.abs(w).max() > 8.0:            # 잡음 창 제외 (과제 에포크와 같은 기준)
                continue
            X.append(w.astype(np.float16))
            sid.append(len(subs))
            got += 1
            if got >= n_per_sub:
                break
        if got == 0:
            continue
        coefs.append(ar.A)
        subs.append(sub)
        if (i + 1) % 50 == 0 or i == len(subjects) - 1:
            print(f"  {tag}: {i + 1}/{len(subjects)}명, 창 {len(X)}개 ({time.time() - t0:.0f}s)", flush=True)
    X, sid, coefs = np.stack(X), np.array(sid, np.int32), np.stack(coefs).astype(np.float32)
    np.savez(f, X=X, sid=sid, coef=coefs, subs=np.array(subs), ch_names=np.array(ch_names))
    return X, sid, coefs, subs, ch_names


# ---------------------------------------------------------------- 과제 에포크 → 학습용 창 모음
def build_task_cache(ep_root, prep_npy, subjects, L, H, order, fit_sec, reject_z, tag, cache_dir, cond=None):
    """사람마다: 과제 에포크의 자극 직후 L+H칸을 창으로 쓴다(채점과 같은 구간, 같은 z-score, 같은 잡음 기준).
    AR 계수는 채점 때와 똑같이 그 사람 휴지기 앞 fit_sec초로 맞춘다."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    files = [(s, ep_root / f"{s}.npz") for s in subjects if (ep_root / f"{s}.npz").exists()]
    f = cache_dir / f"taskep_{tag}_n{len(files)}_L{L}_H{H}_p{order}_fit{int(fit_sec)}s_z{reject_z:g}_{cond or 'all'}.npz"
    if f.exists():
        d = np.load(f, allow_pickle=True)
        print(f"  {tag}: 저장된 창 모음 사용 ({f.name}, 창 {len(d['X'])}개, {len(d['subs'])}명)", flush=True)
        return d["X"], d["sid"], d["coef"], [str(s) for s in d["subs"]], [str(c) for c in d["ch_names"]]
    X, sid, coefs, subs, ch_names = [], [], [], [], None
    t0 = time.time()
    for i, (sub, path) in enumerate(files):
        try:
            x, sfreq, times, ch, d = load_epochs(path)
        except Exception:
            continue
        if ch_names is None:
            ch_names = ch
        elif ch != ch_names:
            continue
        x = zscore(x, d["ch_mean"].astype(np.float32), d["ch_std"].astype(np.float32))
        t_on = int(np.argmin(np.abs(times)))
        w = x[:, t_on:t_on + L + H]
        if w.shape[1] < L + H or not np.isfinite(w).all():
            continue
        if reject_z > 0:
            w = w[np.abs(w).max((1, 2)) <= reject_z]
        if len(w) < 2:
            continue
        segs, rch = resting_segments(prep_npy, sub, cond)
        if segs is None or rch != ch:
            continue
        try:
            ar = SubjectAR(order=order).fit(take_chunks(segs, int(fit_sec * sfreq)), H)
        except Exception:
            continue
        X.append(w.astype(np.float16))
        sid.extend([len(subs)] * len(w))
        coefs.append(ar.A)
        subs.append(sub)
        if (i + 1) % 50 == 0 or i == len(files) - 1:
            print(f"  {tag}: {i + 1}/{len(files)}명, 에포크 {sum(len(a) for a in X)}개 ({time.time() - t0:.0f}s)", flush=True)
    if not X:
        raise SystemExit(f"{tag}: 쓸 수 있는 과제 에포크가 없음 ({ep_root})")
    X, sid, coefs = np.concatenate(X), np.array(sid, np.int32), np.stack(coefs).astype(np.float32)
    np.savez(f, X=X, sid=sid, coef=coefs, subs=np.array(subs), ch_names=np.array(ch_names))
    return X, sid, coefs, subs, ch_names


def batches(n, bs, shuffle, rng):
    idx = rng.permutation(n) if shuffle else np.arange(n)
    for a in range(0, n, bs):
        yield np.sort(idx[a:a + bs])


@torch.no_grad()
def eval_windows(model, X, sid, coef, L, bs, device):
    """휴지기 창에서의 MSE: 모델, AR."""
    model.eval()
    se_m = se_a = 0.0
    n = 0
    coef_t = torch.from_numpy(coef).to(device)
    for ix in batches(len(X), bs, False, None):
        x = torch.from_numpy(X[ix].astype(np.float32)).to(device)
        c = coef_t[torch.from_numpy(sid[ix]).long().to(device)]
        ctx, y = x[:, :L], x[:, L:]
        se_m += ((model(ctx, c) - y) ** 2).mean((1, 2)).sum().item()
        se_a += ((ar_rollout(ctx, c, y.shape[1]) - y) ** 2).mean((1, 2)).sum().item()
        n += len(ix)
    return se_m / n, se_a / n


# ---------------------------------------------------------------- 과제 에포크에서 채점
@torch.no_grad()
def test_on_task(model, cfg, subjects, L, H, order, fit_sec, reject_z, ch_names, device, limit=None, cond=None):
    ep_root = Path(cfg["paths"].get("task_epochs_root", "data/task_epochs"))
    prep_npy = Path(cfg["paths"].get("prep_npy", "data/prep_npy"))
    files = [ep_root / f"{s}.npz" for s in subjects if (ep_root / f"{s}.npz").exists()]
    if limit:
        files = files[:limit]
    model.eval()
    rows = []
    for f in files:
        sub = f.stem
        x, sfreq, times, ch, d = load_epochs(f)
        if ch != ch_names:
            continue
        x = zscore(x, d["ch_mean"].astype(np.float32), d["ch_std"].astype(np.float32))
        t_on = int(np.argmin(np.abs(times)))
        if reject_z > 0:
            x = x[np.abs(x[:, t_on:t_on + L + H, :]).max((1, 2)) <= reject_z]
        if len(x) < 2:
            continue
        segs, rch = resting_segments(prep_npy, sub, cond)
        if segs is None or rch != ch:
            continue
        ar = SubjectAR(order=order).fit(take_chunks(segs, int(fit_sec * sfreq)), H)
        ctx = torch.from_numpy(x[:, t_on:t_on + L]).to(device)
        y = x[:, t_on + L:t_on + L + H]
        c = torch.from_numpy(ar.A).to(device)[None].expand(len(x), -1, -1)
        def loo(e):          # 같은 사람의 "다른" 에포크들 평균 (자기 자신 제외)
            return (e.sum(0, keepdims=True) - e) / max(len(e) - 1, 1)
        m = model(ctx, c).float().cpu().numpy()
        a = ar_rollout(ctx, c, H).cpu().numpy()
        # *_erp: 예측 + 그 사람의 다른 에포크들에서 구한 평균 오차(= 예측이 놓친 자극 고정 반응).
        #        구조 결합의 대조군: 구조 없이 "그 사람의 평균 반응"만 더했을 때의 점수.
        preds = {"model": m, "ar": a, "erp_loo": loo(y), "model_erp": m + loo(y - m), "ar_erp": a + loo(y - a)}
        row = {"subject": sub, "n_epochs": len(x)}
        for k, p in preds.items():
            sc = scores(p, y)
            row[f"{k}_r2"], row[f"{k}_steps"] = sc["r2"], sc["r2_per_step"]
        rows.append(row)
    return rows


def train(args, cfg, run, tr_subs, va_subs, n_test, L, H, prep_npy, cond, device, rng):
    if args.max_subjects:
        tr_subs, va_subs = tr_subs[:args.max_subjects], va_subs[:max(2, args.max_subjects // 5)]
    print(f"device={device}  mode={args.mode}  spatial={args.spatial}  휴지기 구간={args.cond}  입력 {L}칸 → 예측 {H}칸  "
          f"train {len(tr_subs)}명 / val {len(va_subs)}명 / test {n_test}명", flush=True)

    cache = Path(cfg["paths"].get("cache_root", "data/cache_task_train"))
    if args.train_data == "task":
        ep_tr = Path(args.task_train_root)
        print(f"과제 에포크 모으는 중 ({ep_tr})", flush=True)
        Xtr, sid_tr, coef_tr, s_tr, ch_names = build_task_cache(
            ep_tr, prep_npy, tr_subs, L, H, args.order, args.fit_sec, args.reject_z, "train", cache, cond)
        Xva, sid_va, coef_va, s_va, _ = build_task_cache(
            ep_tr, prep_npy, va_subs, L, H, args.order, args.fit_sec, args.reject_z, "val", cache, cond)
        where = "과제"
    else:
        print("휴지기 창 모으는 중 (처음 한 번만 오래 걸림)", flush=True)
        Xtr, sid_tr, coef_tr, s_tr, ch_names = build_resting_cache(
            prep_npy, tr_subs, L, H, args.order, args.fit_sec, args.windows_per_subject, args.seed, "train", cache, cond)
        Xva, sid_va, coef_va, s_va, _ = build_resting_cache(
            prep_npy, va_subs, L, H, args.order, args.fit_sec, max(20, args.windows_per_subject // 3), args.seed, "val", cache, cond)
        where = "휴지기"
    C = Xtr.shape[2]
    print(f"학습 재료: {where}.  창 수 train {len(Xtr)} ({len(s_tr)}명) / val {len(Xva)} ({len(s_va)}명)  (전극 {C}개)", flush=True)

    model = TaskForecaster(C, L, H, mode=args.mode, spatial=args.spatial).to(device)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=device, weights_only=False)["model"])
        print(f"출발점: {args.init} (이어서 학습)", flush=True)
    n_param = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    coef_tr_t = torch.from_numpy(coef_tr).to(device)

    v0, va_ar = eval_windows(model, Xva, sid_va, coef_va, L, args.batch_size, device)
    print(f"모델 파라미터 {n_param:,}개.  [val, {where}] 학습 전 모델 MSE {v0:.4f}   AR MSE {va_ar:.4f}", flush=True)

    best, bad = float("inf"), 0
    with open(run / "log.csv", "w", newline="") as fh:
        log = csv.writer(fh)
        log.writerow(["epoch", "train_mse", "val_mse", "val_ar_mse", "val_gain_vs_ar", "sec"])
        for ep in range(1, args.epochs + 1):
            t0 = time.time()
            model.train()
            tot = cnt = 0.0
            for ix in batches(len(Xtr), args.batch_size, True, rng):
                x = torch.from_numpy(Xtr[ix].astype(np.float32)).to(device)
                c = coef_tr_t[torch.from_numpy(sid_tr[ix]).long().to(device)]
                loss = torch.nn.functional.mse_loss(model(x[:, :L], c), x[:, L:])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tot += loss.item() * len(ix)
                cnt += len(ix)
            val, _ = eval_windows(model, Xva, sid_va, coef_va, L, args.batch_size, device)
            sched.step(val)
            gain = 1 - val / va_ar
            mark = ""
            if val < best - 1e-6:
                best, bad, mark = val, 0, " *"
                torch.save({"model": model.state_dict(), "args": vars(args), "ch_names": ch_names,
                            "context": L, "horizon": H}, run / "best.pt")
            else:
                bad += 1
            log.writerow([ep, round(tot / cnt, 5), round(val, 5), round(va_ar, 5), round(gain, 4), round(time.time() - t0, 1)])
            fh.flush()
            print(f"epoch {ep:2d}  train {tot / cnt:.4f}  val {val:.4f}  (AR 대비 {gain * 100:+.1f}%)  "
                  f"{time.time() - t0:.0f}s{mark}", flush=True)
            if bad >= args.patience:
                print("조기 종료", flush=True)
                break

    return best, va_ar, int(len(Xtr)), model, n_param, ch_names, len(s_tr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/task.yaml")
    ap.add_argument("--splits", default="runs_full/splits.json", help="사람 단위 분할 (train/val/test)")
    ap.add_argument("--mode", choices=["ar_residual", "plain"], default="ar_residual")
    ap.add_argument("--spatial", choices=["none", "learned"], default="none")
    ap.add_argument("--name", help="결과 폴더 이름 (기본: mode-spatial)")
    ap.add_argument("--context-ms", type=float, default=40.0)
    ap.add_argument("--horizon-ms", type=float, default=300.0)
    ap.add_argument("--fit-sec", type=float, default=60.0, help="AR을 맞출 휴지기 길이(초)")
    ap.add_argument("--order", type=int, default=10)
    ap.add_argument("--cond", choices=["all", "eyes_open", "eyes_closed"], default="all",
                    help="휴지기 중 어떤 상태의 구간을 쓸지 (학습 창과 AR 적합 모두). 과제는 눈 뜬 상태이므로 eyes_open이 더 가까움")
    ap.add_argument("--windows-per-subject", type=int, default=150)
    ap.add_argument("--max-subjects", type=int, help="train/val 사람 수 제한 (빠른 확인용)")
    ap.add_argument("--test-limit", type=int, help="test 사람 수 제한 (빠른 확인용)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--reject-z", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude", default="data_lists/task_exclude.txt", help="평가(과제 에포크)에서 뺄 사람 목록")
    ap.add_argument("--exclude-rest", default="data_lists/rest_exclude.txt", help="학습·검증(휴지기)에서 뺄 사람 목록")
    ap.add_argument("--train-data", choices=["rest", "task"], default="rest", help="학습 재료: 휴지기 창 / 과제 에포크")
    ap.add_argument("--task-train-root", default="data/task_epochs_train", help="학습·검증용 과제 에포크 폴더 (평가용 data/task_epochs와 분리)")
    ap.add_argument("--exclude-task-train", default="data_lists/tasktrain_exclude.txt", help="학습·검증용 과제 에포크에서 뺄 사람 목록 (20 Hz 잡음)")
    ap.add_argument("--init", help="이 best.pt에서 출발해 이어서 학습 (예: 휴지기로 학습한 모델)")
    ap.add_argument("--eval-only", action="store_true", help="학습을 건너뛰고 저장된 best.pt로 채점만 다시 함")
    args = ap.parse_args()

    cfg = load_config(args.config)
    sf = cfg["preprocess"]["sfreq"]
    L, H = int(round(args.context_ms / 1000 * sf)), int(round(args.horizon_ms / 1000 * sf))
    prep_npy = Path(cfg["paths"].get("prep_npy", "data/prep_npy"))
    cond = None if args.cond == "all" else args.cond
    name = args.name or (f"{args.mode}-{args.spatial}" + ("" if cond is None else f"-{cond}")
                         + ("" if args.train_data == "rest" else "-task") + ("-ft" if args.init else ""))
    run = Path(cfg["paths"].get("runs_root", "runs_task")) / name
    run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    split = json.loads(Path(args.splits).read_text())
    ex_task, ex_rest = load_exclude(args.exclude), load_exclude(args.exclude_rest)
    test_subs = [x for x in split["test"] if x not in ex_task]
    tr_subs = [x for x in split["train"] if x not in ex_rest]
    va_subs = [x for x in split["val"] if x not in ex_rest]
    if args.train_data == "task":
        ex_tt = load_exclude(args.exclude_task_train)
        tr_subs, va_subs = [x for x in tr_subs if x not in ex_tt], [x for x in va_subs if x not in ex_tt]
    print(f"제외: 평가 {len(split['test']) - len(test_subs)}명, 학습 {len(split['train']) - len(tr_subs)}명, 검증 {len(split['val']) - len(va_subs)}명", flush=True)
    best, va_ar, n_train, n_tr_subs = None, None, None, None
    if args.eval_only:
        ck = torch.load(run / "best.pt", map_location=device, weights_only=False)
        ch_names = ck["ch_names"]
        model = TaskForecaster(len(ch_names), L, H, mode=args.mode, spatial=args.spatial).to(device)
        n_param = sum(p.numel() for p in model.parameters())
        print(f"채점만 다시 함 (저장된 {run}/best.pt 사용)", flush=True)
    else:
        best, va_ar, n_train, model, n_param, ch_names, n_tr_subs = train(args, cfg, run, tr_subs, va_subs, len(test_subs), L, H, prep_npy, cond, device, rng)
    if (run / "best.pt").exists():
        model.load_state_dict(torch.load(run / "best.pt", map_location=device, weights_only=False)["model"])
    print("\n과제 에포크(test)에서 채점 중", flush=True)
    rows = test_on_task(model, cfg, test_subs, L, H, args.order, args.fit_sec, args.reject_z,
                        ch_names, device, args.test_limit, cond)
    if not rows:
        raise SystemExit("채점된 사람이 없음 (data/task_epochs, splits의 test 목록 확인)")
    summ = {"n_subjects": len(rows), "n_epochs_total": int(sum(r["n_epochs"] for r in rows)),
            "mode": args.mode, "spatial": args.spatial, "fit_sec": args.fit_sec, "cond": args.cond, "n_params": n_param,
            "train_data": args.train_data, "init": args.init, "train_subjects": n_tr_subs,
            "train_windows": n_train, "val_mse": best, "val_ar_mse": va_ar,
            "excluded_test": sorted(ex_task & set(split["test"])), "methods": {}}
    for k in ("model", "ar", "erp_loo", "model_erp", "ar_erp"):
        r2 = np.array([r[f"{k}_r2"] for r in rows])
        steps = np.array([r[f"{k}_steps"] for r in rows]).mean(0)
        summ["methods"][k] = {"r2_mean": float(r2.mean()), "r2_std": float(r2.std()), "r2_median": float(np.median(r2)),
                              "r2_per_step_mean": steps.round(4).tolist()}
    diff = np.array([r["model_r2"] - r["ar_r2"] for r in rows])
    summ["model_minus_ar"] = {"mean": float(diff.mean()), "std": float(diff.std()),
                              "frac_subjects_model_better": float((diff > 0).mean())}
    (run / "metrics.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False))
    with open(run / "per_subject.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["subject", "n_epochs", "model_r2", "ar_r2", "erp_loo_r2", "model_erp_r2", "ar_erp_r2"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    label = {"model": f"신경망({args.mode})", "ar": f"AR({args.order}) {int(args.fit_sec)}초", "erp_loo": "ERP 평균",
             "model_erp": "신경망 + 평균 반응", "ar_erp": "AR + 평균 반응"}
    idx = [0, 4, 14, 24, 39, 54, 74]
    t_ms = [int(args.context_ms + (i + 1) * 1000 / sf) for i in idx]
    print(f"\n[test, 과제 에포크] {len(rows)}명, 입력 {args.context_ms:.0f}ms → 예측 {args.horizon_ms:.0f}ms")
    print(f"{'':20s}{'R² mean':>9}{'±sd':>8}{'median':>9}   시점별 R² (자극 후 {t_ms} ms)")
    for k in ("model", "ar", "erp_loo", "model_erp", "ar_erp"):
        m = summ["methods"][k]
        print(f"{label[k]:20s}{m['r2_mean']:>9.3f}{m['r2_std']:>8.3f}{m['r2_median']:>9.3f}   "
              f"{[round(m['r2_per_step_mean'][i], 3) for i in idx]}")
    d = summ["model_minus_ar"]
    print(f"신경망 − AR: 평균 {d['mean']:+.4f} (±{d['std']:.4f}),  신경망이 더 나은 사람 {d['frac_subjects_model_better'] * 100:.0f}%")
    print(f"→ {run}/metrics.json, per_subject.csv, log.csv")


if __name__ == "__main__":
    main()

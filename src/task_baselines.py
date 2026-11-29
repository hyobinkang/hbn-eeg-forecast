"""과제(surroundSupp) 자극 직후 예측 — 기준선 평가.

질문: 자극 시작 직후 처음 40 ms(10샘플)만 보고, 그 뒤 300 ms(75샘플)를 얼마나 맞출 수 있나?

기준선 (사람별로 따로 계산, 마지막에 사람 평균)
- zero         : 미래 = 0 (z-score 단위의 '평균')
- persistence  : 미래 = 마지막 값 그대로
- erp_loo      : 같은 사람의 다른 에포크 평균(leave-one-out). 자극 고정 신호라면 이게 꽤 강함.
                 → 신경망이 이것도 못 이기면 "그 사람의 평균 반응"을 외운 것과 다를 바 없음
- ar{p}_{N}s   : 그 사람 휴지기 변환본(z-score) 앞 N초(5/10/60)로 맞춘 채널별 AR(p). 채널당 계수 p+1개.
- var{p}_{N}s  : 같은 N초로 맞춘 VAR(p) (채널 간 관계 포함, 채널당 계수 p×C+1개).
                 ridge는 적합 구간 뒤 20%에서 H칸 이어 예측 오차로 고름 (과제 데이터는 안 씀).

입력 형식
- 과제 에포크 : data/task_epochs/{sub}.npz  (src.task_epochs 출력, µV, ch_mean/ch_std 포함)
- 휴지기      : data/prep_npy/{sub}.npy + {sub}.meta.npz  (scripts/convert_prep.py 출력)

사용:
    python -m src.task_baselines --config configs/task.yaml
    python -m src.task_baselines --config configs/task.yaml --fit-sec 5 10 60 --limit 20   # 빠른 확인
결과: runs_task/baselines/metrics.json, per_subject.csv
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from src.config import load_config


def load_exclude(path):
    """제외할 사람 목록 파일(한 줄에 ID 하나, # 뒤는 설명). 파일이 없으면 빈 집합."""
    if not path or not Path(path).exists():
        return set()
    return {l.split()[0] for l in Path(path).read_text().splitlines() if l.strip() and not l.lstrip().startswith("#")}


# ---------------------------------------------------------------- 에포크 읽기
EPOCH_KEYS = ("epochs", "data", "X")


def load_epochs(path, norm="task"):
    """에포크 npz → (n_ep, T, C) z-score 배열, sfreq, times(초), ch_names.

    키 이름이 task_epochs.py와 다르면 여기만 고치면 됨.
    norm: 'task' = 파일 안의 ch_mean/ch_std(과제 데이터 통계)로 z-score
          'none' = 그대로(µV). 휴지기 통계로 맞추려면 --norm prep (아래 main 참고)
    """
    d = np.load(path, allow_pickle=True)
    key = next((k for k in EPOCH_KEYS if k in d.files), None)
    if key is None:
        raise KeyError(f"{path.name}: 에포크 배열 키를 못 찾음. 있는 키: {d.files}")
    x = d[key].astype(np.float32)
    sfreq = float(d["sfreq"])
    ch_names = [str(c) for c in d["ch_names"]]
    C = len(ch_names)
    if x.ndim != 3:
        raise ValueError(f"{path.name}: 에포크 배열이 3차원이 아님 {x.shape}")
    if x.shape[1] == C and x.shape[2] != C:      # MNE 관례 (n_ep, C, T) → (n_ep, T, C)
        x = x.transpose(0, 2, 1)
    elif x.shape[2] != C:
        raise ValueError(f"{path.name}: 채널 축을 못 찾음 {x.shape}, C={C}")
    T = x.shape[1]
    if "times" in d.files:
        times = d["times"].astype(np.float64)
    else:
        tmin = float(d["tmin"]) if "tmin" in d.files else -0.2
        times = tmin + np.arange(T) / sfreq
    return x, sfreq, times, ch_names, d


def zscore(x, mu, sd):
    return (x - mu[None, None, :]) / (sd[None, None, :] + 1e-6)


# ---------------------------------------------------------------- 사람별 선형 모델 (numpy)
RIDGES = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)      # 상대 ridge 후보: lam = r × (XtX 대각 평균)


def take_chunks(segments, n_samples):
    """구간들의 앞에서부터 총 n_samples 만큼 잘라 리스트로 (구간 경계는 넘지 않음)."""
    out, used = [], 0
    for s in segments:
        if used >= n_samples:
            break
        c = s[: n_samples - used]
        out.append(c.astype(np.float64))
        used += len(c)
    return out


def split_chunks(chunks, frac=0.8):
    """시간 순서로 앞 frac = 적합용, 뒤 = ridge 고르기용."""
    cut = int(sum(len(c) for c in chunks) * frac)
    tr, va, seen = [], [], 0
    for c in chunks:
        k = min(max(cut - seen, 0), len(c))
        if k > 0:
            tr.append(c[:k])
        if k < len(c):
            va.append(c[k:])
        seen += len(c)
    return tr, va


def lagged(s, p):
    ts = np.arange(p, len(s))
    return np.stack([s[ts - k] for k in range(1, p + 1)], axis=1), s[ts]      # (n, p, C) 최근 lag 먼저, (n, C)


class _Linear:
    """공통: 적합 구간 앞 80%로 맞추고 뒤 20%에서 H칸 이어 예측 오차로 ridge를 고른 뒤, 전체로 다시 맞춤.
    (과제 데이터는 ridge 선택에 전혀 쓰지 않음)"""

    def __init__(self, order=10):
        self.p, self.A, self.ridge = order, None, None

    def fit(self, chunks, horizon, ridges=RIDGES):
        chunks = [c for c in chunks if len(c) > self.p]
        if not chunks:
            raise ValueError("적합용 표본이 없음")
        tr, va = split_chunks(chunks)
        tr = [c for c in tr if len(c) > self.p]
        ctx, tgt = [], []
        for c in va:
            for t in range(0, len(c) - self.p - horizon + 1, self.p):
                ctx.append(c[t:t + self.p]); tgt.append(c[t + self.p:t + self.p + horizon])
        best = ridges[-1]
        if tr and ctx and len(ridges) > 1:
            ctx, tgt = np.stack(ctx).astype(np.float32), np.stack(tgt)
            G, B = self._gram(tr)
            errs = []
            for r in ridges:
                self.A = self._solve(G, B, r)
                with np.errstate(all="ignore"):
                    e = float(((self.predict(ctx, horizon) - tgt) ** 2).mean())
                errs.append(e if np.isfinite(e) else np.inf)
            best = ridges[int(np.argmin(errs))]
        G, B = self._gram(chunks)
        self.A, self.ridge = self._solve(G, B, best), best
        return self


class SubjectVAR(_Linear):
    """VAR(p): 모든 채널의 과거 p칸 → 다음 1칸. 채널당 계수 p×C+1개 (129채널이면 1,291개)."""

    def _gram(self, chunks):
        C = chunks[0].shape[1]; D = self.p * C + 1
        G, B = np.zeros((D, D)), np.zeros((D, C))
        for c in chunks:
            lags, y = lagged(c, self.p)
            f = np.concatenate([lags.reshape(len(y), -1), np.ones((len(y), 1))], axis=1)
            G += f.T @ f; B += f.T @ y
        return G, B

    def _solve(self, G, B, r):
        lam = r * np.trace(G) / len(G)
        return np.linalg.solve(G + lam * np.eye(len(G)), B).astype(np.float32)       # (D, C)

    def predict(self, x, horizon):
        n = x.shape[0]
        hist = x[:, -self.p:, :].astype(np.float32)
        outs = []
        for _ in range(horizon):
            f = np.concatenate([hist[:, ::-1, :].reshape(n, -1), np.ones((n, 1), np.float32)], axis=1)
            nxt = f @ self.A
            outs.append(nxt)
            hist = np.concatenate([hist[:, 1:], nxt[:, None]], axis=1)
        return np.stack(outs, axis=1)


class SubjectAR(_Linear):
    """채널별 AR(p): 각 채널이 자기 과거 p칸만 봄. 채널당 계수 p+1개라 5초로도 충분히 맞춰짐."""

    def _gram(self, chunks):
        C = chunks[0].shape[1]; D = self.p + 1
        G, B = np.zeros((C, D, D)), np.zeros((C, D))
        for c in chunks:
            lags, y = lagged(c, self.p)
            f = np.concatenate([lags, np.ones((len(y), 1, C))], axis=1)            # (n, p+1, C)
            G += np.einsum("nic,njc->cij", f, f); B += np.einsum("nic,nc->ci", f, y)
        return G, B

    def _solve(self, G, B, r):
        D = G.shape[1]
        lam = r * np.trace(G, axis1=1, axis2=2) / D
        return np.linalg.solve(G + lam[:, None, None] * np.eye(D), B[..., None])[..., 0].astype(np.float32)   # (C, p+1)

    def predict(self, x, horizon):
        hist = x[:, -self.p:, :].astype(np.float32)
        w, b = self.A[:, :self.p].T, self.A[:, self.p]                              # (p, C), (C,)
        outs = []
        for _ in range(horizon):
            nxt = (hist[:, ::-1, :] * w[None]).sum(1) + b
            outs.append(nxt)
            hist = np.concatenate([hist[:, 1:], nxt[:, None]], axis=1)
        return np.stack(outs, axis=1)


def resting_segments(prep_npy_root, sub, cond=None):
    """convert_prep 결과에서 사용 구간들을 (T_i, C) float32 리스트로. 없으면 None.
    cond: 'eyes_open' 또는 'eyes_closed'를 주면 그 상태의 구간만."""
    npy, meta = Path(prep_npy_root) / f"{sub}.npy", Path(prep_npy_root) / f"{sub}.meta.npz"
    if not (npy.exists() and meta.exists()):
        return None, None
    m = np.load(meta)
    z = np.load(npy, mmap_mode="r")
    segs = [np.asarray(z[int(s):int(e)], dtype=np.float32)
            for s, e, c in zip(m["seg_start"], m["seg_end"], m["seg_cond"]) if cond is None or str(c) == cond]
    if not segs:
        return None, None
    return segs, [str(c) for c in m["ch_names"]]


def front_channels(n):
    """GSN-HydroCel-129 전극 중 머리 가장 앞쪽(눈에 가까운) n개의 이름."""
    import mne
    pos = mne.channels.make_standard_montage("GSN-HydroCel-129").get_positions()["ch_pos"]
    order = sorted(pos, key=lambda c: -pos[c][1])          # y축 = 앞쪽
    return set(order[:n])


# ---------------------------------------------------------------- 지표
def scores(pred, y):
    """pred, y: (n_ep, H, C). 사람 단위 R²(전체 분산 대비), MSE, 칸별 MSE·R², 시공간 상관."""
    err = (pred - y) ** 2
    mse = float(err.mean())
    var = float(y.var())                                   # 0 예측의 MSE와 거의 같음 (평균≈0)
    r2 = 1.0 - mse / max(var, 1e-12)
    mse_step = err.mean((0, 2))                            # (H,)
    var_step = y.var((0, 2)) + 1e-12
    r2_step = 1.0 - mse_step / var_step
    # 시공간 상관: 에포크마다 (H×C)를 펼쳐 피어슨 상관, 에포크 평균
    p = pred.reshape(len(pred), -1) - pred.reshape(len(pred), -1).mean(1, keepdims=True)
    t = y.reshape(len(y), -1) - y.reshape(len(y), -1).mean(1, keepdims=True)
    corr = (p * t).sum(1) / (np.sqrt((p ** 2).sum(1) * (t ** 2).sum(1)) + 1e-12)
    return {"r2": r2, "mse": mse, "corr": float(corr.mean()),
            "mse_per_step": mse_step.round(5).tolist(), "r2_per_step": r2_step.round(4).tolist()}


# ---------------------------------------------------------------- 메인
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/task.yaml")
    ap.add_argument("--context-ms", type=float, default=40.0, help="자극 시작 후 입력 길이 (ms)")
    ap.add_argument("--horizon-ms", type=float, default=300.0, help="예측 길이 (ms)")
    ap.add_argument("--fit-sec", type=float, nargs="+", default=[5, 10, 60], help="VAR 적합용 휴지기 길이(초)")
    ap.add_argument("--var-order", type=int, default=None, help="기본: config baselines.var_order (10)")
    ap.add_argument("--norm", choices=["task", "subject"], default="task",
                    help="task: 전극마다 따로 크기를 1로 맞춤(기본). "
                         "subject: 전극별 평균만 빼고, 크기는 그 사람의 전극 전체에 숫자 하나로 맞춤(전극 간 크기 차이 보존)")
    ap.add_argument("--no-var", action="store_true", help="VAR 생략 (빠른 비교용)")
    ap.add_argument("--limit", type=int, help="앞 N명만 (빠른 확인)")
    ap.add_argument("--reject-z", type=float, default=8.0,
                    help="입력+정답 구간에 |z|가 이 값을 넘는 에포크는 잡음으로 보고 제외 (휴지기 창과 같은 8). 0이면 끄기")
    ap.add_argument("--epochs-root", help="에포크 폴더 덮어쓰기 (전처리 비교 실험용)")
    ap.add_argument("--drop-front", type=int, default=0,
                    help="머리 가장 앞쪽 전극 N개를 채점에서 제외 (눈 깜빡임 영향 확인용). 예: 25")
    ap.add_argument("--exclude", default="data_lists/task_exclude.txt",
                    help="평가에서 뺄 사람 목록 (scripts/check_20hz.py 가 만듦). 파일이 없으면 아무도 안 뺌")
    ap.add_argument("--out", default="runs_task/baselines")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ep_root = Path(args.epochs_root or cfg["paths"].get("task_epochs_root", "data/task_epochs"))
    front = front_channels(args.drop_front) if args.drop_front else set()
    if front:
        print(f"채점 제외 전극(앞쪽 {len(front)}개): {sorted(front, key=lambda c: (len(c), c))}", flush=True)
    prep_npy = Path(cfg["paths"].get("prep_npy", "data/prep_npy"))
    order = args.var_order or cfg.get("baselines", {}).get("var_order", 10)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    files = sorted(ep_root.glob("sub-*.npz"))
    excl = load_exclude(args.exclude)
    if excl:
        n0 = len(files)
        files = [f for f in files if f.stem not in excl]
        print(f"제외 목록({args.exclude}) 적용: {n0}명 → {len(files)}명", flush=True)
    if args.limit:
        files = files[: args.limit]
    if not files:
        raise SystemExit(f"{ep_root} 에 에포크 npz가 없음")
    print(f"에포크 파일 {len(files)}개, AR/VAR(p={order}), 적합 길이 {args.fit_sec}초", flush=True)

    per_sub, skipped = [], []
    names = (["zero", "persistence", "erp_loo"] + [f"ar{order}_{int(s)}s" for s in args.fit_sec]
             + [f"var{order}_{int(s)}s" for s in args.fit_sec])
    t0 = time.time()
    for i, f in enumerate(files):
        sub = f.stem
        ts = time.time()
        try:
            x, sfreq, times, ch, d = load_epochs(f)
        except Exception as e:
            skipped.append(f"{sub}: {e}")
            continue
        if "ch_mean" in d.files and "ch_std" in d.files:
            mu, sd = d["ch_mean"].astype(np.float32), d["ch_std"].astype(np.float32)
        else:
            mu, sd = x.mean((0, 1)), x.std((0, 1))              # 파일에 없으면 에포크 전체로 계산
        xz = zscore(x, mu, sd)                                  # 전극별 z-score: 잡음 에포크 판정은 항상 이것으로
        if args.norm == "task":
            x = xz
        else:                                                   # subject: 크기는 숫자 하나(전극별 표준편차의 평균)
            x = (x - mu[None, None, :]) / (float(sd.mean()) + 1e-6)
        t_on = int(np.argmin(np.abs(times)))                    # 자극 시작(0초) 인덱스
        L = int(round(args.context_ms / 1000 * sfreq))
        H = int(round(args.horizon_ms / 1000 * sfreq))
        if t_on + L + H > x.shape[1]:
            skipped.append(f"{sub}: 에포크 길이 부족 (T={x.shape[1]}, 필요 {t_on + L + H})")
            continue
        n_all = len(x)
        if args.reject_z > 0:
            keep = np.abs(xz[:, t_on:t_on + L + H, :]).max((1, 2)) <= args.reject_z
            x = x[keep]
            if len(x) < 2:
                skipped.append(f"{sub}: 잡음 제외 후 에포크 {len(x)}개")
                continue
        ctx = x[:, t_on:t_on + L, :]                            # (n_ep, L, C)
        y = x[:, t_on + L:t_on + L + H, :]                      # (n_ep, H, C)
        n_ep = len(x)

        row = {"subject": sub, "n_epochs": n_ep, "n_rejected": n_all - n_ep}
        preds = {
            "zero": np.zeros_like(y),
            "persistence": np.repeat(ctx[:, -1:, :], H, axis=1),
        }
        # ERP leave-one-out: (전체 합 - 자기 자신) / (n-1)
        tot = y.sum(0, keepdims=True)
        preds["erp_loo"] = (tot - y) / max(n_ep - 1, 1)

        segs, rch = resting_segments(prep_npy, sub)
        if segs is None:
            row["var_note"] = "휴지기 변환본 없음"
        elif rch != ch:
            row["var_note"] = "채널 순서 불일치"
        else:
            p_use = min(order, L)
            if L < order:
                row["var_note"] = f"입력 {L}칸 < 차수 {order}: 차수를 {L}로 낮춤"
            for s in args.fit_sec:
                ch_ = take_chunks(segs, int(s * sfreq))
                for tag, cls in ((("ar", SubjectAR),) if args.no_var else (("ar", SubjectAR), ("var", SubjectVAR))):
                    m = cls(order=p_use).fit(ch_, H)
                    with np.errstate(all="ignore"):
                        pr = m.predict(ctx, H)
                    pr = np.nan_to_num(pr, nan=1e6, posinf=1e6, neginf=-1e6)
                    preds[f"{tag}{order}_{int(s)}s"] = pr
                    row[f"{tag}{order}_{int(s)}s_ridge"] = m.ridge

        if front:
            keep_ch = np.array([c not in front for c in ch])
            y = y[:, :, keep_ch]
            preds = {k: v[:, :, keep_ch] for k, v in preds.items()}
        for name, p in preds.items():
            sc = scores(p, y)
            row[f"{name}_r2"] = sc["r2"]
            row[f"{name}_mse"] = sc["mse"]
            row[f"{name}_corr"] = sc["corr"]
            row[f"{name}_r2_early"] = float(np.mean(sc["r2_per_step"][:L]))      # 예측 첫 40 ms 구간
            row[f"{name}_div"] = float((np.abs(p).max((1, 2)) > 10).mean())       # 발산한 에포크 비율 (|z|>10)
            row[f"{name}_steps"] = sc
        per_sub.append(row)
        print(f"  {i + 1}/{len(files)} {sub}  에포크 {n_ep} (제외 {n_all - n_ep}), {time.time() - ts:.1f}s"
              f" (누적 {time.time() - t0:.0f}s){'  ' + row['var_note'] if 'var_note' in row else ''}", flush=True)

    if not per_sub:
        raise SystemExit("평가된 사람이 없음: " + "; ".join(skipped[:5]))

    # ---- 집계: 사람 평균(±표준편차), 칸별 평균
    summary = {"n_subjects": len(per_sub), "n_epochs_total": int(sum(r["n_epochs"] for r in per_sub)),
               "n_rejected_total": int(sum(r["n_rejected"] for r in per_sub)), "reject_z": args.reject_z,
               "context_ms": args.context_ms, "horizon_ms": args.horizon_ms, "var_order": order,
               "fit_sec": args.fit_sec, "norm": args.norm, "epochs_root": str(ep_root),
               "drop_front": args.drop_front, "baselines": {}}
    for name in names:
        rows = [r for r in per_sub if f"{name}_r2" in r]
        if not rows:
            continue
        r2 = np.array([r[f"{name}_r2"] for r in rows])
        mse = np.array([r[f"{name}_mse"] for r in rows])
        corr = np.array([r[f"{name}_corr"] for r in rows])
        steps = np.array([r[f"{name}_steps"]["r2_per_step"] for r in rows]).mean(0)
        early = np.array([r[f"{name}_r2_early"] for r in rows])
        div = np.array([r[f"{name}_div"] for r in rows])
        rd = [r[f"{name}_ridge"] for r in rows if f"{name}_ridge" in r]
        summary["baselines"][name] = {
            "r2_early_mean": float(early.mean()), "diverged_frac": float(div.mean()),
            "ridge_median": float(np.median(rd)) if rd else None,
            "frac_subjects_beating_zero": float((r2 > 0).mean()),
            "n": len(rows), "r2_mean": float(r2.mean()), "r2_std": float(r2.std()),
            "r2_median": float(np.median(r2)), "mse_mean": float(mse.mean()),
            "corr_mean": float(corr.mean()), "r2_per_step_mean": steps.round(4).tolist()}
    summary["skipped"] = skipped
    (out / "metrics.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))

    keys = ["subject", "n_epochs", "n_rejected", "var_note"] + [f"{n}_{m}" for n in names for m in ("r2", "r2_early", "mse", "corr", "div", "ridge")]
    with open(out / "per_subject.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(per_sub)

    print(f"\n[task baselines] {len(per_sub)}명, 입력 {args.context_ms:.0f}ms → 예측 {args.horizon_ms:.0f}ms"
          f"  (R²: 1=완벽, 0=0예측과 같음, 음수=0예측보다 나쁨)")
    print("첫40ms = 예측 구간의 처음 40 ms만 본 R², 발산 = |z|>10까지 튄 에포크 비율, >0 = R²가 0보다 큰 사람 비율")
    print(f"{'baseline':<14}{'R² mean':>9}{'±sd':>8}{'median':>9}{'첫40ms':>8}{'corr':>7}{'발산':>7}{'>0':>6}{'ridge':>8}{'n':>5}")
    for name, s in summary["baselines"].items():
        rd = f"{s['ridge_median']:g}" if s["ridge_median"] is not None else "-"
        print(f"{name:<14}{s['r2_mean']:>9.3f}{s['r2_std']:>8.3f}{s['r2_median']:>9.3f}{s['r2_early_mean']:>9.3f}"
              f"{s['corr_mean']:>7.3f}{s['diverged_frac']:>8.2f}{s['frac_subjects_beating_zero']:>6.2f}{rd:>8}{s['n']:>5}")
    print(f"잡음 제외 에포크: {summary['n_rejected_total']} / {summary['n_rejected_total'] + summary['n_epochs_total']}"
          f"  (|z| > {args.reject_z})")
    if skipped:
        print(f"건너뜀 {len(skipped)}명 (metrics.json의 skipped 참고)")
    print(f"→ {out}/metrics.json, per_subject.csv")


if __name__ == "__main__":
    main()

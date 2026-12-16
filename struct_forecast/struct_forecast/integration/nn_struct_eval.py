# 팀 신경망 예측 + 구조 잔차 결합 평가

from __future__ import annotations

import argparse
import glob
import json
import os
import time
import traceback

import numpy as np
import pandas as pd

from ..structure.atlas import OCCIPITAL, region_index
from ..structure.prior import StructuralPrior
from .run_task_eval import aligned_K
from .struct_erp import ERPConfig, ShrinkERP, StructERP, build_bank
from .team_io import TeamRepo


# 팀 예측 npz 읽기
def _load_pred(path):
    z = np.load(path, allow_pickle=False)
    tr = lambda k: np.transpose(z[k].astype(np.float64), (0, 2, 1))
    return {"y": tr("y"), "nn": tr("model"), "ar": tr("ar"), "ctx": tr("ctx"),
            "ch_names": [str(c) for c in z["ch_names"]], "keep_idx": z["keep_idx"],
            "r2_nn_team": float(z["r2_model"]), "r2_ar_team": float(z["r2_ar"])}


# 예측과 에포크 시행 일치 확인
def _check_align(d, ep, tol):
    if d["ch_names"] != list(ep["ch_names"]):
        return "채널 순서 불일치"
    a, b = d["ctx"], ep["ctx"].astype(np.float64)
    if a.shape != b.shape:
        return f"시행 수 불일치 (예측 {a.shape[0]}, 에포크 {b.shape[0]})"
    err = float(np.abs(a - b).max())
    return None if err < tol else f"ctx 차이 {err:.3f}"


# 대상자 1명 조건별 평가
def eval_subject(sub, d, prior, team, a):
    sf = team.sfreq
    y, ctx = d["y"], d["ctx"]
    N, L, H = y.shape[0], ctx.shape[1], y.shape[1]
    if N < 6:
        return [], {"subject": sub, "skip": f"시행 {N}개"}
    ep = team.epochs(sub, L, H, a.reject_z)
    if ep is None:
        if a.ch_std_map is None or sub not in a.ch_std_map:
            return [], {"subject": sub, "skip": "팀 레포에 과제 에포크 없음"}
        ep = {"ch_names": d["ch_names"], "ch_std": a.ch_std_map[sub]}
    else:
        why = _check_align(d, ep, a.align_tol)
        if why:
            return [], {"subject": sub, "skip": why}
    K = aligned_K(prior, d["ch_names"], ep["ch_std"])
    T, R = L + H, len(prior.labels)
    expect = region_index(prior.labels, OCCIPITAL)
    entry = np.asarray(expect) if a.entry == "occipital" else np.arange(R)
    ecfg = ERPConfig(delays_ms=tuple(a.delays_ms), ridge=tuple(a.ridge), f_local=tuple(a.f_local),
                     v_grid=tuple(a.v_grid), tau_local=a.tau, gain=a.gain)

    rows = []
    info = {"subject": sub, "n_epochs": N, "r2_nn_team": d["r2_nn_team"], "r2_ar_team": d["r2_ar_team"]}

    # 점수 행 추가
    def add(model, cond, pred, **extra):
        s = team.scores(pred, y)
        st = np.asarray(s["r2_per_step"], float)
        late = max(0, int(round((a.late_ms - a.context_ms) / 1000 * sf)))
        rows.append({"subject": sub, "model": model, "condition": cond, "r2": float(s["r2"]),
                     "r2_late": float(np.mean(st[late:])) if late < len(st) else np.nan,
                     "n_epochs": N, **extra})

    rng = np.random.default_rng(a.seed)
    shots = {n: [rng.choice(N, n, replace=False) for _ in range(a.repeats)] for n in a.shots if 2 <= n <= N - 2}
    sh = ShrinkERP()

    # 적은 시행 수 조건 평가
    def shot_eval(label, cond, P, Rf, make_E, **extra):
        for n, subsets in shots.items():
            r2 = []
            for idx in subsets:
                rest = np.setdiff1d(np.arange(N), idx)
                E = make_E(Rf[idx])
                s = team.scores(P[rest] + E[:, L:], y[rest])
                r2.append(s["r2"])
            rows.append({"subject": sub, "model": f"{label}@{n}", "condition": cond, "r2": float(np.mean(r2)),
                         "r2_late": np.nan, "n_epochs": N, "n_shot": n, **extra})

    for base in a.bases:
        P = d[base]
        Rf = np.concatenate([ctx, y - P], 1)
        add(base, "-", P)

        loo = (Rf.sum(0, keepdims=True) - Rf) / (N - 1)
        add(f"{base}+resid", "-", P + loo[:, L:])
        shot_eval(f"{base}+resid", "-", P, Rf, lambda Ys: Ys.mean(0, keepdims=True))

        sh_sel = sh.select(Rf)
        add(f"{base}+resid_shrink", "-", P + sh.loo(Rf, sh_sel)[:, L:], shrink_rank=sh_sel[0], shrink_alpha=sh_sel[1])
        shot_eval(f"{base}+resid_shrink", "-", P, Rf, lambda Ys: sh.apply(Ys.mean(0), sh.select(Ys))[None])

        for cond in a.conditions:
            view = prior.view(cond, seed=a.seed)
            none = cond == "none"
            vs = [6.0] if none else list(ecfg.v_grid)
            banks = {v: build_bank(view, K, v, sf, T, ecfg, no_coupling=none, entry=entry) for v in vs}
            se = StructERP(banks, sf, ecfg)
            sel = se.select(Rf)
            extra = {"delay_ms": sel[1] / sf * 1000, "ridge": sel[2], "v_used": sel[0] if not none else np.nan}
            add(f"{base}+resid_struct", cond, P + se.loo(Rf, sel)[:, L:], **extra)
            shot_eval(f"{base}+resid_struct", cond, P, Rf,
                      lambda Ys: se.hat(Ys.mean(0, keepdims=True), se.select(Ys)))

            a_sel = _struct_alpha(se, Rf, sel, sh.alphas)
            add(f"{base}+resid_struct_a", cond, P + a_sel * se.loo(Rf, sel)[:, L:], alpha=a_sel, **extra)

            # 구조 투영 + 크기 배율 계산
            def make_sa(Ys):
                s_ = se.select(Ys)
                return _struct_alpha(se, Ys, s_, sh.alphas) * se.hat(Ys.mean(0, keepdims=True), s_)
            shot_eval(f"{base}+resid_struct_a", cond, P, Rf, make_sa)
    return rows, info


# 구조 투영 크기 배율 선택
def _struct_alpha(se, Y, sel, alphas):
    A, B = Y[0::2].mean(0, keepdims=True), Y[1::2].mean(0, keepdims=True)
    hA, hB = se.hat(A, sel), se.hat(B, sel)
    err = [np.sum((a * hA - B) ** 2) + np.sum((a * hB - A) ** 2) for a in alphas]
    return float(alphas[int(np.argmin(err))])


# 결과 표와 Wilcoxon 검정 저장
def summarize(out):
    from scipy.stats import wilcoxon
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(out, "rows_shard*.csv")))])
    df["key"] = df.model + "|" + df.condition.astype(str)
    piv = df.pivot_table(index="subject", columns="key", values="r2")
    lines = [f"# 신경망 + 구조 잔차 결과 (대상자 {len(piv)}명)", "", "## 방법별 R² (중앙값, 평균)", "",
             "| 방법 | 조건 | 중앙값 | 평균 |", "|---|---|---|---|"]
    for k in sorted(piv.columns):
        m, c = k.split("|")
        lines.append(f"| {m} | {c} | {piv[k].median():.4f} | {piv[k].mean():.4f} |")

    # 두 조건 대응 비교
    def cmp(a_, b_, label):
        if a_ not in piv or b_ not in piv:
            return
        x = (piv[a_] - piv[b_]).dropna()
        if len(x) < 2:
            return
        p = wilcoxon(x).pvalue if np.any(x != 0) else 1.0
        lines.append(f"| {label} | {len(x)} | {x.median():+.4f} | {int((x > 0).sum())}/{len(x)} | {p:.3f} |")

    lines += ["", "## 대응 비교 (대상자 단위 Wilcoxon)", "",
              "| 비교 | n | 차이 중앙값 | 앞선 수 | p |", "|---|---|---|---|---|"]
    for b in ("nn", "ar"):
        own = f"{b}+resid_struct|own"
        cmp(own, f"{b}|-", f"{b}: 구조 − 단독")
        cmp(own, f"{b}+resid_struct|none", f"{b}: 구조 − 퍼짐 없음")
        cmp(own, f"{b}+resid_struct|shuffled", f"{b}: 구조 − 섞은 배선")
        cmp(own, f"{b}+resid|-", f"{b}: 구조 − 잔차 그대로")
        cmp(own, f"{b}+resid_shrink|-", f"{b}: 구조 − 잔차 축소")
        own_a = f"{b}+resid_struct_a|own"
        cmp(own_a, f"{b}+resid_shrink|-", f"{b}: 구조+축소 − 잔차 축소")
        cmp(own_a, f"{b}+resid_struct_a|none", f"{b}: 구조+축소 − 퍼짐 없음+축소")
        cmp(own_a, f"{b}+resid_struct_a|shuffled", f"{b}: 구조+축소 − 섞은 배선+축소")
        for n in sorted(df.n_shot.dropna().unique().astype(int)) if "n_shot" in df else []:
            cmp(f"{b}+resid_struct@{n}|own", f"{b}+resid@{n}|-", f"{b} 시행 {n}개: 구조 − 잔차 그대로")
            cmp(f"{b}+resid_struct@{n}|own", f"{b}+resid_shrink@{n}|-", f"{b} 시행 {n}개: 구조 − 잔차 축소")
            cmp(f"{b}+resid_struct_a@{n}|own", f"{b}+resid_shrink@{n}|-", f"{b} 시행 {n}개: 구조+축소 − 잔차 축소")
    open(os.path.join(out, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


# 인자 처리와 대상자 반복
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summarize", default=None, help="결과 폴더를 주면 요약만 한다")
    ap.add_argument("--team-root")
    ap.add_argument("--team-config", default="configs/task.yaml")
    ap.add_argument("--manifest", help="구조 쪽 struct_out/manifest.csv")
    ap.add_argument("--pred-dir", help="팀 신경망 예측 sub-ID.npz 폴더")
    ap.add_argument("--out", default="eval_nn")
    ap.add_argument("--bases", default="nn,ar", help="잔차를 계산할 데이터 모델")
    ap.add_argument("--conditions", default="own,shuffled,none")
    ap.add_argument("--context-ms", type=float, default=40.0)
    ap.add_argument("--late-ms", type=float, default=120.0)
    ap.add_argument("--reject-z", type=float, default=8.0)
    ap.add_argument("--ch-std", default=None,
                    help="과제 에포크가 없는 사람용. 팀이 보낸 ch_std_all.npz (키 sub-ID, 값 전극별 표준편차, 예측 파일과 같은 전극 순서)")
    ap.add_argument("--align-tol", type=float, default=0.05, help="ctx 정렬 확인 허용 오차 (float16 반올림)")
    ap.add_argument("--tau", type=float, default=0.075)
    ap.add_argument("--gain", type=float, default=0.86)
    ap.add_argument("--delays-ms", default="20,40,60,80,100,120")
    ap.add_argument("--ridge", default="0.001,0.01,0.1,1,10")
    ap.add_argument("--f-local", default="0,6,10")
    ap.add_argument("--v-grid", default="3,5,7,10,15,20")
    ap.add_argument("--entry", default="occipital", choices=["occipital", "all"])
    ap.add_argument("--shots", default="5,10,20")
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    a = ap.parse_args()
    if a.summarize:
        summarize(a.summarize)
        return
    if not (a.team_root and a.manifest and a.pred_dir):
        ap.error("--team-root, --manifest, --pred-dir가 필요하다")
    a.bases, a.conditions = a.bases.split(","), a.conditions.split(",")
    a.ch_std_map = None
    if a.ch_std:
        z = np.load(a.ch_std)
        a.ch_std_map = {k.replace("sub-", ""): z[k].astype(np.float32) for k in z.files}
        print(f"ch_std 파일: {len(a.ch_std_map)}명")
    a.delays_ms = [float(x) for x in a.delays_ms.split(",")]
    a.ridge = [float(x) for x in a.ridge.split(",")]
    a.f_local = [float(x) for x in a.f_local.split(",")]
    a.v_grid = [float(x) for x in a.v_grid.split(",")]
    a.shots = [int(x) for x in a.shots.split(",") if x]
    os.makedirs(a.out, exist_ok=True)
    json.dump({k: v for k, v in vars(a).items() if k != "ch_std_map"}, open(os.path.join(a.out, f"args_shard{a.shard}.json"), "w"), indent=1)

    team = TeamRepo(a.team_root, a.team_config)
    man = pd.read_csv(a.manifest, dtype={"subject": str})
    man["subject"] = man.subject.str.replace("sub-", "", regex=False)
    prior_path = dict(zip(man.subject, man.prior))
    preds = {os.path.basename(p)[4:-4]: p for p in glob.glob(os.path.join(a.pred_dir, "sub-*.npz"))}
    todo = sorted(s for s in preds if s in prior_path)
    print(f"예측 {len(preds)}명 -> 구조 있음 {len(todo)}명")
    todo = todo[a.shard::a.n_shards]

    rows, infos = [], []
    for i, sub in enumerate(todo):
        t0 = time.time()
        try:
            r, info = eval_subject(sub, _load_pred(preds[sub]), StructuralPrior.load(prior_path[sub]), team, a)
        except Exception as e:
            r, info = [], {"subject": sub, "skip": f"오류 {e!r}"[:300], "trace": traceback.format_exc()[-800:]}
        rows += r
        infos.append(info)
        get = lambda m, c: next((round(x["r2"], 4) for x in r if x["model"] == m and x["condition"] == c), None)
        msg = info.get("skip") or (f"시행 {info['n_epochs']}, nn {get('nn', '-')} -> +resid {get('nn+resid', '-')}"
                                   f" / +struct(own) {get('nn+resid_struct', 'own')}")
        print(f"[{i + 1}/{len(todo)}] sub-{sub} {time.time() - t0:.0f}s {msg}", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(a.out, f"rows_shard{a.shard}.csv"), index=False)
        pd.DataFrame(infos).to_csv(os.path.join(a.out, f"subjects_shard{a.shard}.csv"), index=False)
    if a.n_shards == 1:
        summarize(a.out)


if __name__ == "__main__":
    main()

# AR/신경망 + 구조 ERP 대상자 내 평가

from __future__ import annotations

import argparse
import json
import os
import time
import traceback

import numpy as np
import pandas as pd

from ..structure.atlas import OCCIPITAL, region_index
from ..structure.connectome import spectral_normalize
from ..structure.prior import CONDITIONS, StructuralPrior
from .data_models import TeamAR, TeamNN
from .struct_erp import ERPConfig, ShrinkERP, StructERP, build_bank
from .struct_erp import combine as se_combine
from .structural_correction import CorrectionConfig, StructuralCorrection
from .team_io import TeamRepo


# 리드필드를 팀 채널 순서, 스케일에 맞춤
def aligned_K(prior: StructuralPrior, ch_names, ch_std):
    if prior.K is None or prior.ch_names is None:
        raise ValueError("prior에 리드필드 없음 (build prior --eeg-info --trans 필요)")
    miss = [c for c in ch_names if c not in prior.ch_names]
    if miss:
        raise ValueError(f"리드필드에 없는 채널 {miss[:5]}")
    K = prior.K[[prior.ch_names.index(c) for c in ch_names]]
    return K / (np.asarray(ch_std, float)[:, None] + 1e-12)


# 본인 제외 템플릿 구조
class LooTemplate:
    # train 구조 평균 계산
    def __init__(self, priors_train):
        self.W = {p.subject: p.W for p in priors_train}
        self.L = {p.subject: p.L_mm for p in priors_train}
        self.Ws, self.Ls = sum(self.W.values()), sum(self.L.values())

    # 템플릿 조건 뷰 생성
    def view(self, prior):
        n, W, L = len(self.W), self.Ws, self.Ls
        if prior.subject in self.W:
            n, W, L = n - 1, W - self.W[prior.subject], L - self.L[prior.subject]
        v = prior.view("own")
        v.W, v.L_m = spectral_normalize(W / n), (L / n) / 1000.0
        return v


# R²와 사건 성분 R² 계산
def _score(team, pred, y, late, base=None):
    sc = team.scores(pred, y)
    st = np.asarray(sc["r2_per_step"], float)
    out = {"r2": sc["r2"], "mse": sc["mse"], "corr": sc["corr"], "r2_per_step": st,
           "r2_late": float(np.mean(st[late:])) if late < len(st) else np.nan, "r2_event": np.nan}
    if base is not None:
        out["r2_event"] = team.scores(pred - base, y - base)["r2"]
    return out


# 반복 점수 평균
def _mean_scores(ss):
    return {k: (np.mean([s[k] for s in ss], 0)) for k in ss[0]}


# 대상자 1명 조건별 평가
def eval_subject(sub, prior, team, a, loo):
    sf = team.sfreq
    L, H = int(round(a.context_ms / 1000 * sf)), int(round(a.horizon_ms / 1000 * sf))
    late = max(0, int(round((a.late_ms - a.context_ms) / 1000 * sf)))
    ep = team.epochs(sub, L, H, a.reject_z)
    if ep is None:
        return [], {"subject": sub, "skip": "과제 에포크 없음"}
    if len(ep["ctx"]) < 4:
        return [], {"subject": sub, "skip": f"잡음 제외 후 에포크 {len(ep['ctx'])}개"}
    segs_all, rch = team.rest(sub, None)
    segs_closed, _ = team.rest(sub, "eyes_closed")
    if segs_all is None or rch != ep["ch_names"]:
        return [], {"subject": sub, "skip": "휴지기 없음 또는 채널 순서 불일치"}
    if segs_closed is None:
        return [], {"subject": sub, "skip": "눈감음 휴지기 없음"}
    pre, ctx, y = ep["pre"], ep["ctx"], ep["y"]
    K = aligned_K(prior, ep["ch_names"], ep["ch_std"])
    N, T = len(y), L + H
    Yf = np.concatenate([ctx, y], 1).astype(np.float64)

    ar = TeamAR(team, segs_all, sf, H, order=a.order, fit_sec=a.fit_sec)
    data_models = {ar.name: ar}
    if a.nn_run:
        nn = TeamNN(team, a.nn_run, ar)
        if nn.ch_names != ep["ch_names"]:
            raise ValueError("신경망 채널 순서 불일치")
        data_models[nn.name] = nn
    P0 = {name: dm.predict(ctx) for name, dm in data_models.items()}

    expect = region_index(prior.labels, OCCIPITAL)
    R = len(prior.labels)
    entry = np.asarray(expect) if a.entry == "occipital" else np.arange(R)
    info = {"subject": sub, "n_epochs": N, "n_rejected": ep["n_all"] - N,
            "global_dev": prior.global_dev, "split": "test", "entry": a.entry, "v_mode": a.v_mode}
    rows = []

    # 점수 행 추가
    def add(model, cond, s, **extra):
        rows.append({"subject": sub, "model": model, "condition": cond, "r2": float(s["r2"]),
                     "mse": float(s["mse"]), "corr": float(s["corr"]),
                     "r2_early": float(np.mean(s["r2_per_step"][:L])),
                     "r2_late": float(s["r2_late"]), "r2_event": float(s["r2_event"]),
                     "r2_per_step": json.dumps([round(float(x), 4) for x in s["r2_per_step"]]),
                     "n_epochs": N, "global_dev": prior.global_dev, **extra})

    # 데이터 모델별 사건 항 결합과 채점
    def with_dm(model, cond, E, idx=None, **extra):
        out = {}
        for name, dm in data_models.items():
            c, yy, p0 = (ctx, y, P0[name]) if idx is None else (ctx[idx], y[idx], P0[name][idx])
            P = se_combine(dm, c, E, L, p0)
            out[name] = (P, _score(team, P, yy, late, base=p0))
            if model is not None:
                add(f"{name}+{model}", cond, out[name][1], **extra)
        return out

    erp_loo = (Yf.sum(0, keepdims=True) - Yf) / (N - 1)
    add("zero", "-", _score(team, np.zeros_like(y), y, late))
    add("persistence", "-", _score(team, np.repeat(ctx[:, -1:], H, 1), y, late))
    add("erp_loo", "-", _score(team, erp_loo[:, L:], y, late))
    for name in data_models:
        add(name, "-", _score(team, P0[name], y, late, base=P0[name]))
    with_dm("erp", "-", erp_loo)

    sh = ShrinkERP()
    sh_sel = sh.select(Yf)
    Es = sh.loo(Yf, sh_sel)
    add("erp_shrink", "-", _score(team, Es[:, L:], y, late), shrink_rank=sh_sel[0], shrink_alpha=sh_sel[1])
    with_dm("erp_shrink", "-", Es, shrink_rank=sh_sel[0], shrink_alpha=sh_sel[1])

    rng = np.random.default_rng(a.seed)
    shots = {n: [rng.choice(N, n, replace=False) for _ in range(a.repeats)] for n in a.shots if 2 <= n <= N - 2}

    # 적은 시행 수 조건 평가
    def shot_eval(label, cond, make_E, **extra):
        for n, subsets in shots.items():
            ss = {name: [] for name in data_models}
            for idx in subsets:
                rest = np.setdiff1d(np.arange(N), idx)
                E = make_E(Yf[idx])
                for name, (_, sc_) in with_dm(None, cond, E, idx=rest).items():
                    ss[name].append(sc_)
            for name in data_models:
                add(f"{name}+{label}@{n}", cond, _mean_scores(ss[name]), n_shot=n, **extra)

    shot_eval("erp", "-", lambda Ys: Ys.mean(0, keepdims=True))
    shot_eval("erp_shrink", "-", lambda Ys: sh.apply(Ys.mean(0), sh.select(Ys))[None])

    cfg = CorrectionConfig(tau_local=a.tau, gain=a.gain, sgm_seconds=a.sgm_seconds, sgm_rank=a.sgm_rank)
    ecfg = ERPConfig(delays_ms=tuple(a.delays_ms), ridge=tuple(a.ridge), f_local=tuple(a.f_local),
                     v_grid=tuple(a.v_grid), tau_local=a.tau, gain=a.gain)
    n_ex = min(a.save_examples, N)
    ex = {"y": y[:n_ex], "ctx": ctx[:n_ex], "pre": pre[:n_ex], "ch_names": np.array(ep["ch_names"]),
          "sfreq": sf, "L": L, "H": H, "expect": expect, "labels": np.array(prior.labels),
          "centroids_mm": prior.centroids_mm, "global_dev": np.float64(prior.global_dev or np.nan),
          "erp_mean": Yf.mean(0), "erp_shrink": sh.apply(Yf.mean(0), sh_sel), "entry": entry}
    for name, dm in data_models.items():
        ex[f"pred__{name}__-"] = P0[name][:n_ex]
        ex[f"pred__{name}+erp__-"] = se_combine(dm, ctx[:n_ex], erp_loo[:n_ex], L, P0[name][:n_ex])

    for cond in a.conditions:
        view = loo.view(prior) if (cond == "template" and loo is not None) else prior.view(cond, seed=a.seed)
        none = cond == "none"
        sc = StructuralCorrection(view, K, cfg, no_coupling=none)
        if a.legacy:
            sc.fit(segs_closed, sf, L, H)
        elif a.v_mode == "rest" or a.sgm_diag:
            sc.fit_dynamics(segs_closed, sf)
        if hasattr(sc, "params"):
            info.update({f"{cond}_v_rest": sc.params.v, f"{cond}_f0": sc.params.f0,
                         f"{cond}_loop_gain": sc.params.loop_gain, f"{cond}_psd_ratio": sc.psd_ratio,
                         "sgm_seconds": sc.fit_seconds})

        if none:
            vs = [6.0]
        elif a.v_mode == "rest":
            vs = [float(sc.v)]
        else:
            vs = list(ecfg.v_grid)
        banks = {v: build_bank(view, K, v, sf, T, ecfg, no_coupling=none, entry=entry) for v in vs}
        se = StructERP(banks, sf, ecfg)
        sel = se.select(Yf)
        Eh = se.loo(Yf, sel)
        en = se.region_energy(Yf.mean(0, keepdims=True), sel, R)
        extra = {"delay_ms": sel[1] / sf * 1000, "ridge": sel[2], "v_used": sel[0] if not none else np.nan,
                 "occ_frac": float(en[expect].sum()) if (len(expect) and a.entry == "all") else np.nan,
                 "chance_occ": len(expect) / R}
        info.update({f"{cond}_delay_ms": extra["delay_ms"], f"{cond}_v_used": extra["v_used"],
                     f"{cond}_occ_frac": extra["occ_frac"]})
        add("struct_erp", cond, _score(team, Eh[:, L:], y, late), **extra)
        for name, (P, _) in with_dm("struct_erp", cond, Eh, **extra).items():
            ex[f"pred__{name}+struct_erp__{cond}"] = P[:n_ex]

        shot_eval("struct_erp", cond, lambda Ys: se.hat(Ys.mean(0, keepdims=True), se.select(Ys)))

        ex[f"erp_hat__{cond}"] = se.hat(Yf.mean(0, keepdims=True), sel)[0]
        ex[f"region_energy__{cond}"] = en
        ex[f"delay_ms__{cond}"] = np.float64(extra["delay_ms"])
        ex[f"v__{cond}"] = np.float64(sel[0])
        if hasattr(sc, "params"):
            ex[f"psd_model__{cond}"] = sc.psd_model()
            ex["freqs"], ex["psd_data"] = sc.freqs, sc.psd_data

        if a.legacy:
            bg_obs = ar.predict(pre[:, -max(a.order, 1):], L)
            k, amp, rank = sc.localize(ctx - bg_obs)
            C = prior.centroids_mm
            loc = {"hit_top1": float(np.mean(np.isin(k, expect))),
                   "hit_top5": float(np.mean(rank[:, expect].min(1) < 5)),
                   "loc_err_mm": float(np.mean(np.linalg.norm(C[k][:, None] - C[expect][None], axis=-1).min(1))),
                   "chance_top1": len(expect) / R}
            for name, dm in data_models.items():
                add(f"{name}+struct", cond, _score(team, sc.combine(dm, ctx, k, amp), y, late, base=P0[name]), **loc)

    if a.save_examples >= 0:
        os.makedirs(os.path.join(a.out, "examples"), exist_ok=True)
        np.savez_compressed(os.path.join(a.out, "examples", f"sub-{sub}.npz"), **ex)
    return rows, info


# 인자 처리와 대상자 반복
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--team-root", required=True, help="팀 레포 hbn-eeg-forecast 경로 (data/, runs_full/ 포함)")
    ap.add_argument("--team-config", default="configs/task.yaml")
    ap.add_argument("--splits", default="runs_full/splits.json")
    ap.add_argument("--exclude", default="data_lists/task_exclude.txt")
    ap.add_argument("--manifest", required=True, help="구조 쪽 struct_out/manifest.csv")
    ap.add_argument("--out", default="eval_task")
    ap.add_argument("--nn-run", default=None, help="팀 신경망 결과 폴더 (best.pt), 예: <team-root>/runs_task/ar_residual-none")
    ap.add_argument("--conditions", default="own,shuffled,none", help=f"{','.join(CONDITIONS)} 중 선택")
    ap.add_argument("--template", default="consensus", choices=["consensus", "loo_mean"])
    ap.add_argument("--context-ms", type=float, default=40.0)
    ap.add_argument("--horizon-ms", type=float, default=300.0)
    ap.add_argument("--reject-z", type=float, default=8.0)
    ap.add_argument("--order", type=int, default=10)
    ap.add_argument("--fit-sec", type=float, default=60.0, help="AR 적합 휴지기 길이 (팀 기본 60 s)")
    ap.add_argument("--sgm-seconds", type=float, default=120.0, help="v 적합에 쓰는 눈감음 휴지기 상한")
    ap.add_argument("--tau", type=float, default=0.075)
    ap.add_argument("--gain", type=float, default=0.86)
    ap.add_argument("--sgm-rank", type=int, default=30, help="SGM 적합 주성분 수")
    ap.add_argument("--delays-ms", default="20,40,60,80,100,120", help="피질 진입 지연 후보")
    ap.add_argument("--ridge", default="0.001,0.01,0.1,1,10", help="릿지 후보 (기저 그람 고유값 평균 대비)")
    ap.add_argument("--f-local", default="0,6,10", help="국소 응답. 0은 1차 감쇠, 양수는 감쇠 진동 주파수 Hz")
    ap.add_argument("--shots", default="5,10,20", help="ERP에 쓰는 시행 수 조건")
    ap.add_argument("--repeats", type=int, default=20, help="시행 수 조건마다 무작위 반복 횟수")
    ap.add_argument("--entry", default="occipital", choices=["occipital", "all"],
                    help="구조 기저의 진입 영역. occipital: 후두엽 8개(기본), all: 68개 전부(이전 방식)")
    ap.add_argument("--v-mode", default="erp", choices=["erp", "rest"],
                    help="erp: 전도 속도를 평균 반응 교차검증으로 고름(기본) / rest: 휴지기 SGM 값")
    ap.add_argument("--v-grid", default="3,5,7,10,15,20", help="--v-mode erp일 때 v 후보 (m/s)")
    ap.add_argument("--sgm-diag", type=int, default=1, help="1이면 v-mode erp여도 SGM을 진단용으로 적합")
    ap.add_argument("--late-ms", type=float, default=120.0, help="후반 R² 구간 시작 (자극 후 ms)")
    ap.add_argument("--legacy", action="store_true", help="기존 시행별 위치 추정 보정도 같이 평가")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--save-examples", type=int, default=5,
                    help="피험자마다 시각화용으로 저장할 예시 에포크 수 (예측 파형). -1이면 저장 안 함")
    a = ap.parse_args()
    a.conditions = a.conditions.split(",")
    a.delays_ms = [float(x) for x in a.delays_ms.split(",")]
    a.ridge = [float(x) for x in a.ridge.split(",")]
    a.f_local = [float(x) for x in a.f_local.split(",")]
    a.shots = [int(x) for x in a.shots.split(",") if x]
    a.v_grid = [float(x) for x in a.v_grid.split(",")]
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.out, f"args_shard{a.shard}.json"), "w"), indent=1)

    team = TeamRepo(a.team_root, a.team_config)
    split = team.splits(a.splits)
    excl = team.exclude(a.exclude)
    man = pd.read_csv(a.manifest, dtype={"subject": str})
    man["subject"] = man.subject.str.replace("sub-", "", regex=False)
    prior_path = dict(zip(man.subject, man.prior))
    test = sorted(s for s, k in split.items() if k == "test" and s not in excl)
    have_ep = {p.stem.replace("sub-", "") for p in team.task_epochs.glob("sub-*.npz")}
    todo = [s for s in test if s in have_ep and s in prior_path]
    print(f"test {len(test)}명 -> 과제 에포크 {len([s for s in test if s in have_ep])}명 -> 구조 있음 {len(todo)}명")
    todo = todo[: a.limit] if a.limit else todo
    todo = todo[a.shard::a.n_shards]

    loo = None
    if a.template == "loo_mean" and "template" in a.conditions:
        loo = LooTemplate([StructuralPrior.load(prior_path[s]) for s, k in split.items()
                           if k == "train" and s in prior_path])
    rows, infos = [], []
    for i, sub in enumerate(todo):
        t0 = time.time()
        try:
            r, info = eval_subject(sub, StructuralPrior.load(prior_path[sub]), team, a, loo)
        except Exception as e:
            r, info = [], {"subject": sub, "skip": f"오류 {e!r}"[:300], "trace": traceback.format_exc()[-800:]}
        rows += r
        infos.append(info)
        own = [round(x["r2"], 4) for x in r if x["condition"] == "own" and x["model"].endswith("+struct_erp")]
        msg = info.get("skip") or f"에포크 {info.get('n_epochs')}, +struct_erp(own) R² {own}"
        print(f"[{i + 1}/{len(todo)}] sub-{sub} {time.time() - t0:.0f}s {msg}", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(a.out, f"rows_shard{a.shard}.csv"), index=False)
        pd.DataFrame(infos).to_csv(os.path.join(a.out, f"subjects_shard{a.shard}.csv"), index=False)


if __name__ == "__main__":
    main()

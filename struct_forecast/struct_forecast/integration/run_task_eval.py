"""구조 보정과 팀 데이터 모델을 같은 에포크, 같은 채점으로 평가한다.

대상은 팀 test 중 과제 에포크와 구조 prior가 있는 피험자다.

1. 팀 코드로 에포크를 읽고 |z|>8 에포크를 뺀다.
2. 휴지기로 AR을 적합한다. 신경망 체크포인트가 있으면 같이 쓴다.
3. 리드필드를 팀 채널 순서로 맞추고 채널 표준편차로 나눈다.
4. 조건마다 v를 적합하고 시작 영역을 추정해 예측한다.
5. 팀 scores()로 채점하고 후두엽 적중률을 센다.

결과는 rows_shard*.csv, subjects_shard*.csv, examples/sub-ID.npz에 쓴다.

사용: python -m struct_forecast.integration.run_task_eval --team-root <팀 레포> --manifest struct_out/manifest.csv --out eval_task
"""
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
from .structural_correction import CorrectionConfig, StructuralCorrection
from .team_io import TeamRepo


def aligned_K(prior: StructuralPrior, ch_names, ch_std):
    if prior.K is None or prior.ch_names is None:
        raise ValueError("prior에 리드필드 없음 (build prior --eeg-info --trans 필요)")
    miss = [c for c in ch_names if c not in prior.ch_names]
    if miss:
        raise ValueError(f"리드필드에 없는 채널 {miss[:5]}")
    K = prior.K[[prior.ch_names.index(c) for c in ch_names]]
    return K / (np.asarray(ch_std, float)[:, None] + 1e-12)


class LooTemplate:
    """기존 방식 템플릿. train W 평균(본인 제외)을 정규화하고 L은 평균한다."""

    def __init__(self, priors_train):
        self.W = {p.subject: p.W for p in priors_train}
        self.L = {p.subject: p.L_mm for p in priors_train}
        self.Ws, self.Ls = sum(self.W.values()), sum(self.L.values())

    def view(self, prior):
        n, W, L = len(self.W), self.Ws, self.Ls
        if prior.subject in self.W:
            n, W, L = n - 1, W - self.W[prior.subject], L - self.L[prior.subject]
        v = prior.view("own")
        v.W, v.L_m = spectral_normalize(W / n), (L / n) / 1000.0
        return v


def eval_subject(sub, prior, team, a, loo):
    sf = team.sfreq
    L, H = int(round(a.context_ms / 1000 * sf)), int(round(a.horizon_ms / 1000 * sf))
    ep = team.epochs(sub, L, H, a.reject_z)
    if ep is None:
        return [], {"subject": sub, "skip": "과제 에포크 없음"}
    if len(ep["ctx"]) < 2:
        return [], {"subject": sub, "skip": f"잡음 제외 후 에포크 {len(ep['ctx'])}개"}
    segs_all, rch = team.rest(sub, None)
    segs_closed, _ = team.rest(sub, "eyes_closed")
    if segs_all is None or rch != ep["ch_names"]:
        return [], {"subject": sub, "skip": "휴지기 없음 또는 채널 순서 불일치"}
    if segs_closed is None:
        return [], {"subject": sub, "skip": "눈감음 휴지기 없음"}
    pre, ctx, y = ep["pre"], ep["ctx"], ep["y"]
    K = aligned_K(prior, ep["ch_names"], ep["ch_std"])

    ar = TeamAR(team, segs_all, sf, H, order=a.order, fit_sec=a.fit_sec)
    data_models = {ar.name: ar}
    if a.nn_run:
        nn = TeamNN(team, a.nn_run, ar)
        if nn.ch_names != ep["ch_names"]:
            raise ValueError("신경망 채널 순서 불일치")
        data_models[nn.name] = nn
    bg_obs = ar.predict(pre[:, -max(a.order, 1):], L)                  # 자극 전 이력으로 그린 첫 40 ms 배경
    ar_pre_full = ar.predict(pre[:, -max(a.order, 1):], L + H)          # 기존 하이브리드용
    resid = ctx - bg_obs

    expect = region_index(prior.labels, OCCIPITAL)
    C = prior.centroids_mm
    info = {"subject": sub, "n_epochs": len(ctx), "n_rejected": ep["n_all"] - len(ctx),
            "global_dev": prior.global_dev, "split": "test"}
    rows = []

    def add(model, cond, pred, k=None, rank=None):
        sc = team.scores(pred, y)
        r = {"subject": sub, "model": model, "condition": cond, "r2": sc["r2"], "mse": sc["mse"],
             "corr": sc["corr"], "r2_early": float(np.mean(sc["r2_per_step"][:L])),
             "r2_per_step": json.dumps(sc["r2_per_step"]), "n_epochs": len(y), "global_dev": prior.global_dev}
        if k is not None and len(expect):
            r["hit_top1"] = float(np.mean(np.isin(k, expect)))
            r["hit_top5"] = float(np.mean(rank[:, expect].min(1) < 5))
            r["loc_err_mm"] = float(np.mean(np.linalg.norm(C[k][:, None] - C[expect][None], axis=-1).min(1)))
            r["chance_top1"] = len(expect) / len(prior.labels)
        rows.append(r)

    add("zero", "-", np.zeros_like(y))
    add("persistence", "-", np.repeat(ctx[:, -1:], H, 1))
    add("erp_loo", "-", (y.sum(0, keepdims=True) - y) / max(len(y) - 1, 1))
    for name, dm in data_models.items():
        add(name, "-", dm.predict(ctx))

    cfg = CorrectionConfig(tau_local=a.tau, gain=a.gain, sgm_seconds=a.sgm_seconds)
    n_ex = min(a.save_examples, len(y))
    ex = {"y": y[:n_ex], "ctx": ctx[:n_ex], "pre": pre[:n_ex], "ch_names": np.array(ep["ch_names"]),
          "sfreq": sf, "L": L, "H": H, "expect": expect, "labels": np.array(prior.labels),
          "centroids_mm": C, "global_dev": np.float64(prior.global_dev or np.nan)}
    for name, dm in data_models.items():
        ex[f"pred__{name}__-"] = dm.predict(ctx[:n_ex])
    for cond in a.conditions:
        view = loo.view(prior) if (cond == "template" and loo is not None) else prior.view(cond, seed=a.seed)
        sc = StructuralCorrection(view, K, cfg, no_coupling=(cond == "none")).fit(segs_closed, sf, L, H)
        info.update({f"{cond}_v": sc.params.v, f"{cond}_f0": sc.params.f0,
                     f"{cond}_loop_gain": sc.params.loop_gain, "sgm_seconds": sc.fit_seconds})
        k, amp, rank = sc.localize(resid)
        for name, dm in data_models.items():
            P = sc.combine(dm, ctx, k, amp)
            add(f"{name}+struct", cond, P, k, rank)
            ex[f"pred__{name}+struct__{cond}"] = P[:n_ex]
        Ph = ar_pre_full[:, L:] + sc.event_part(k, amp)[:, L:]
        add("hybrid_original", cond, Ph, k, rank)
        ex[f"pred__hybrid_original__{cond}"] = Ph[:n_ex]
        # 시각화용으로 저장한다
        ex[f"k__{cond}"], ex[f"amp__{cond}"] = k, amp
        ex[f"psd_model__{cond}"] = sc.psd_model()
        ex[f"v__{cond}"] = np.float64(sc.params.v)
        if len(expect):
            ex[f"G_expect__{cond}"] = sc.G[expect].astype(np.float32)
        ex["freqs"], ex["psd_data"] = sc.freqs, sc.psd_data
    if a.save_examples >= 0:
        os.makedirs(os.path.join(a.out, "examples"), exist_ok=True)
        np.savez_compressed(os.path.join(a.out, "examples", f"sub-{sub}.npz"), **ex)
    return rows, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--team-root", required=True, help="팀 레포 hbn-eeg-forecast 경로 (data/, runs_full/ 포함)")
    ap.add_argument("--team-config", default="configs/task.yaml")
    ap.add_argument("--splits", default="runs_full/splits.json")
    ap.add_argument("--exclude", default="data_lists/task_exclude.txt")
    ap.add_argument("--manifest", required=True, help="구조 쪽 struct_out/manifest.csv")
    ap.add_argument("--out", default="eval_task")
    ap.add_argument("--nn-run", default=None, help="팀 신경망 결과 폴더 (best.pt), 예: <team-root>/runs_task/ar_residual-none")
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--template", default="consensus", choices=["consensus", "loo_mean"])
    ap.add_argument("--context-ms", type=float, default=40.0)
    ap.add_argument("--horizon-ms", type=float, default=300.0)
    ap.add_argument("--reject-z", type=float, default=8.0)
    ap.add_argument("--order", type=int, default=10)
    ap.add_argument("--fit-sec", type=float, default=60.0, help="AR 적합 휴지기 길이 (팀 기본 60 s)")
    ap.add_argument("--sgm-seconds", type=float, default=120.0, help="v 적합에 쓰는 눈감음 휴지기 상한")
    ap.add_argument("--tau", type=float, default=0.075)
    ap.add_argument("--gain", type=float, default=0.86)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--save-examples", type=int, default=5,
                    help="피험자마다 시각화용으로 저장할 예시 에포크 수 (예측 파형). -1이면 저장 안 함")
    a = ap.parse_args()
    a.conditions = a.conditions.split(",")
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
        own = [round(x["r2"], 4) for x in r if x["condition"] == "own" and x["model"].endswith("+struct")]
        msg = info.get("skip") or f"에포크 {info.get('n_epochs')}, own+struct R² {own}"
        print(f"[{i + 1}/{len(todo)}] sub-{sub} {time.time() - t0:.0f}s {msg}", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(a.out, f"rows_shard{a.shard}.csv"), index=False)
        pd.DataFrame(infos).to_csv(os.path.join(a.out, f"subjects_shard{a.shard}.csv"), index=False)


if __name__ == "__main__":
    main()

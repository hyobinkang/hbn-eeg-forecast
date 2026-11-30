"""샤드 결과를 모아 표, 통계, 그림을 만든다.

summary.md에 방법별 R², 구조 조건 비교, 시작 위치 적중률,
개인 이득(own - template)과 global_dev의 상관을 쓴다.

사용: python -m struct_forecast.integration.summarize --out eval_task [--participants participants.csv]
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

ORDER = ["own", "template", "shuffled", "none", "-"]


def wtest(d):
    d = d.dropna()
    p = wilcoxon(d).pvalue if len(d) >= 5 and np.any(d != 0) else np.nan
    return f"{d.median():+.4f} | {int((d > 0).sum())}/{len(d)} | {p:.3g}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--participants", default=None, help="participant_id, site, Age 열")
    a = ap.parse_args()
    rows = [pd.read_csv(f, dtype={"subject": str}) for f in sorted(glob.glob(os.path.join(a.out, "rows_shard*.csv")))
            if os.path.getsize(f) > 2]
    subs = pd.concat([pd.read_csv(f, dtype={"subject": str})
                      for f in sorted(glob.glob(os.path.join(a.out, "subjects_shard*.csv")))], ignore_index=True)
    subs.to_csv(os.path.join(a.out, "subjects.csv"), index=False)
    if not rows:
        print("결과 행 없음 -> subjects.csv의 skip 열 확인")
        return
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(os.path.join(a.out, "results.csv"), index=False)
    meta = None
    if a.participants:
        meta = pd.read_csv(a.participants)
        meta["subject"] = meta.participant_id.astype(str).str.replace("sub-", "", regex=False)

    n_skip = int(subs["skip"].notna().sum()) if "skip" in subs else 0
    L = ["# 구조 + 데이터 모델 통합 평가 (자극 후 40 ms -> 300 ms)", "",
         f"- 평가 {df.subject.nunique()}명, 건너뜀 {n_skip}명 (subjects.csv)", "",
         "## 1. 방법별 R² (피험자 평균)", "", "| 방법 | 조건 | R² 평균 | ±sd | 중앙값 | 첫 40 ms R² | top-1 | top-5 | 위치 오차 mm |",
         "|---|---|---|---|---|---|---|---|---|"]
    t = df.groupby(["model", "condition"]).agg(m=("r2", "mean"), s=("r2", "std"), md=("r2", "median"),
                                              e=("r2_early", "mean"),
                                              h1=("hit_top1", "mean") if "hit_top1" in df else ("r2", "size"),
                                              h5=("hit_top5", "mean") if "hit_top5" in df else ("r2", "size"),
                                              le=("loc_err_mm", "mean") if "loc_err_mm" in df else ("r2", "size")).reset_index()
    t["o"] = t.condition.map({c: i for i, c in enumerate(ORDER)})
    base_first = lambda m: (0 if m in ("zero", "persistence", "erp_loo") else 1 if "+" not in m and m != "hybrid_original" else 2)
    t["b"] = t.model.map(base_first)
    for r in t.sort_values(["b", "model", "o"]).itertuples():
        loc = (f"{r.h1:.2f} | {r.h5:.2f} | {r.le:.1f}" if r.condition != "-" and "hit_top1" in df else "- | - | -")
        L.append(f"| {r.model} | {r.condition} | {r.m:+.4f} | {r.s:.4f} | {r.md:+.4f} | {r.e:+.4f} | {loc} |")
    if "chance_top1" in df and df.chance_top1.notna().any():
        L.append(f"\ntop-1 우연 수준 {df.chance_top1.dropna().mean():.2f}")

    L += ["", "## 2. 구조 효과 (피험자 단위 대응 비교, R²)", "", "| 비교 | 중앙값 차 | 앞선 피험자 | Wilcoxon p |", "|---|---|---|---|"]
    piv = df.pivot_table(index="subject", columns=["model", "condition"], values="r2")
    for m in sorted({m for m in df.model if m.endswith("+struct") or m == "hybrid_original"}):
        for b in ("template", "shuffled", "none"):
            if (m, "own") in piv and (m, b) in piv:
                L.append(f"| {m}: own − {b} | {wtest(piv[(m, 'own')] - piv[(m, b)])} |")
        base = m.replace("+struct", "")
        if m.endswith("+struct") and (base, "-") in piv and (m, "own") in piv:
            L.append(f"| {m} own − {base} 단독 | {wtest(piv[(m, 'own')] - piv[(base, '-')])} |")

    L += ["", "## 3. 개인화: 개인 이득(own − template) vs 구조 편차(global_dev)", ""]
    gd = df.groupby("subject").global_dev.first()
    for m in sorted({m for m in df.model if m.endswith("+struct") or m == "hybrid_original"}):
        if (m, "own") in piv and (m, "template") in piv:
            g = (piv[(m, "own")] - piv[(m, "template")])
            ok = g.notna() & gd.reindex(g.index).notna()
            if ok.sum() >= 5:
                rho, p = spearmanr(gd.reindex(g.index)[ok], g[ok])
                L.append(f"- {m}: Spearman ρ = {rho:.3f} (p = {p:.3g}, n = {int(ok.sum())})")
    if meta is not None:
        if "site" in meta:
            L += ["", "## 4. 사이트별 own − shuffled (첫 +struct 모델)"]
            m = next((m for m in sorted(set(df.model)) if m.endswith("+struct")), None)
            if m and (m, "own") in piv and (m, "shuffled") in piv:
                d = (piv[(m, "own")] - piv[(m, "shuffled")]).rename("d").reset_index().merge(meta, on="subject")
                for s, g in d.groupby("site"):
                    L.append(f"- {s}: {g.d.mean():+.4f} (n = {len(g)})")
        if "Age" in meta and "own_v" in subs:
            mm = subs.merge(meta, on="subject").dropna(subset=["Age", "own_v"])
            if len(mm) > 5:
                rho, p = spearmanr(mm.Age, mm.own_v)
                L.append(f"\n- 나이 vs 적합 전도속도(own): Spearman ρ = {rho:.3f} (p = {p:.3g}, n = {len(mm)})")
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    _figures(df, piv, gd, a.out)


def _figures(df, piv, gd, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    for (m, c), g in df.groupby(["model", "condition"]):
        if c not in ("-", "own", "shuffled", "none") or m in ("zero",):
            continue
        st = np.mean([json.loads(s) for s in g.r2_per_step], 0)
        ax[0].plot(40 + 4 * (np.arange(len(st)) + 1), st, label=f"{m} {c}".strip(" -"), lw=1.2)
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set_xlabel("ms after stimulus"); ax[0].set_ylabel("R²"); ax[0].legend(fontsize=6)
    m = next((m for m in sorted(set(df.model)) if m.endswith("+struct")), None)
    if m and (m, "own") in piv and (m, "template") in piv:
        g = piv[(m, "own")] - piv[(m, "template")]
        ax[1].scatter(gd.reindex(g.index), g, s=10)
        ax[1].axhline(0, color="k", lw=0.6)
        ax[1].set_xlabel("global_dev"); ax[1].set_ylabel("own − template R²"); ax[1].set_title(m)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "figures", "summary.png"), dpi=120)


if __name__ == "__main__":
    main()

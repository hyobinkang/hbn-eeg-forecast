# 평가 결과 표, 검정, 그림

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

ORDER = ["own", "template", "shuffled", "none", "-"]
BASELINES = ("zero", "persistence", "erp_loo")


# 대응 Wilcoxon 검정
def wtest(d):
    d = d.dropna()
    p = wilcoxon(d).pvalue if len(d) >= 5 and np.any(d != 0) else np.nan
    return f"{d.median():+.4f} | {int((d > 0).sum())}/{len(d)} | {p:.3g}"


# 구조 모델에 대응하는 대조 모델 이름
def raw_of(m, kind="erp"):
    if m == "struct_erp":
        return "erp_loo" if kind == "erp" else "erp_shrink"
    return m.replace("+struct_erp", "+" + kind)


METRICS = (("r2", "전체 R²"), ("r2_late", "후반 R²"), ("r2_event", "사건 성분 R²"))


# 샤드 결과 합치기와 summary.md 저장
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

    full = df[~df.model.str.contains("@")].copy()
    shot = df[df.model.str.contains("@")].copy()
    piv = full.pivot_table(index="subject", columns=["model", "condition"], values="r2")
    n_skip = int(subs["skip"].notna().sum()) if "skip" in subs else 0

    L = ["# 구조 + 데이터 모델 통합 평가 (자극 후 40 ms -> 300 ms)", "",
         f"- 평가 {df.subject.nunique()}명, 건너뜀 {n_skip}명 (subjects.csv)", "",
         "## 1. 방법별 R² (피험자 평균, ERP는 자기 시행 제외 평균)", "",
         "| 방법 | 조건 | R² 평균 | ±sd | 첫 40 ms R² | 후반 R² | 사건 성분 R² | 진입 지연 ms | v m/s |",
         "|---|---|---|---|---|---|---|---|---|"]
    for c in ("r2_late", "r2_event", "delay_ms", "v_used"):
        if c not in full:
            full[c] = np.nan
    agg = {"m": ("r2", "mean"), "s": ("r2", "std"), "e": ("r2_early", "mean"), "lt": ("r2_late", "mean"),
           "ev": ("r2_event", "mean"), "dl": ("delay_ms", "mean"), "vv": ("v_used", "mean")}
    t = full.groupby(["model", "condition"]).agg(**agg).reset_index()
    t["o"] = t.condition.map({c: i for i, c in enumerate(ORDER)})
    t["b"] = t.model.map(lambda m: 0 if m in BASELINES else 2 if "struct" in m else 1)
    f = lambda x, fmt: "-" if pd.isna(x) else format(x, fmt)
    for r in t.sort_values(["b", "model", "o"]).itertuples():
        L.append(f"| {r.model} | {r.condition} | {r.m:+.4f} | {f(r.s, '.4f')} | {r.e:+.4f} | {f(r.lt, '+.4f')} | "
                 f"{f(r.ev, '+.4f')} | {f(r.dl, '.0f')} | {f(r.vv, '.1f')} |")
    L.append("\n후반 R²: 자극 후 120 ms 이후 칸 평균. 사건 성분 R²: 데이터 모델이 남긴 나머지를 사건 항이 설명한 몫"
             " (데이터 모델 단독은 0).")
    if "occ_frac" in full and full.occ_frac.notna().any():
        L.append(f"후두엽 비중(--entry all일 때) 평균 {full.occ_frac.mean():.2f}, 우연 수준 {full.chance_occ.dropna().mean():.2f}")

    L += ["", "## 2. 구조 효과 (피험자 단위 대응 비교)", "",
          "| 비교 | 지표 | 중앙값 차 | 앞선 피험자 | Wilcoxon p |", "|---|---|---|---|---|"]
    pv = {k: full.pivot_table(index="subject", columns=["model", "condition"], values=k) for k, _ in METRICS
          if full[k].notna().any()}
    for m in sorted({m for m in full.model if "struct_erp" in m}):
        for k, kn in METRICS:
            P = pv.get(k)
            if P is None or (m, "own") not in P or P[(m, "own")].isna().all():
                continue
            for b in ("shuffled", "none", "template"):
                if (m, b) in P:
                    L.append(f"| {m}: own − {b} | {kn} | {wtest(P[(m, 'own')] - P[(m, b)])} |")
            for kind, kname in (("erp", "원시 ERP"), ("erp_shrink", "축소 ERP")):
                if (raw_of(m, kind), "-") in P:
                    L.append(f"| {m} own − {kname} | {kn} | {wtest(P[(m, 'own')] - P[(raw_of(m, kind), '-')])} |")
    for m in sorted({m for m in full.model if m.endswith("+erp")}):
        base = m[:-4]
        if (m, "-") in piv and (base, "-") in piv:
            L.append(f"| {m} − {base} 단독 | 전체 R² | {wtest(piv[(m, '-')] - piv[(base, '-')])} |")

    if len(shot):
        shot["n_shot"] = shot.model.str.split("@").str[1].astype(int)
        shot["family"] = shot.model.str.split("@").str[0]
        L += ["", "## 3. 적은 시행 수: 원시 ERP vs 구조 제약 ERP (R², 피험자 평균)", "",
              "| 데이터 모델 | 시행 수 | 원시 ERP | 축소 ERP | own | shuffled | none | own − 원시 | own − 축소 |",
              "|---|---|---|---|---|---|---|---|---|"]
        sp = shot.pivot_table(index="subject", columns=["family", "condition", "n_shot"], values="r2")
        for fam in sorted({f for f in shot.family if f.endswith("+erp")}):
            sfam = fam.replace("+erp", "+struct_erp")
            for n in sorted(shot.n_shot.unique()):
                g = lambda f, c: sp[(f, c, n)] if (f, c, n) in sp else None
                raw, shr = g(fam, "-"), g(fam.replace("+erp", "+erp_shrink"), "-")
                cells = [f"{x.mean():+.4f}" if x is not None else "-" for x in (raw, shr)]
                for c in ("own", "shuffled", "none"):
                    v = g(sfam, c)
                    cells.append(f"{v.mean():+.4f}" if v is not None else "-")
                own = g(sfam, "own")
                for ref in (raw, shr):
                    cmp = wtest(own - ref) if own is not None and ref is not None else "- | - | -"
                    cells.append(cmp.replace(" | ", " / "))
                L.append(f"| {fam[:-4]} | {n} | " + " | ".join(cells) + " |")
        L.append("\n비교 칸은 중앙값 차 / 앞선 피험자 / Wilcoxon p")

    L += ["", "## 4. 선택된 진입 지연과 전도 속도, SGM 진단", ""]
    for c in ("own", "shuffled", "none", "template"):
        if f"{c}_delay_ms" not in subs:
            continue
        s_ = subs.dropna(subset=[f"{c}_delay_ms"])
        line = f"- {c}: 진입 지연 중앙값 {s_[f'{c}_delay_ms'].median():.0f} ms"
        if f"{c}_v_used" in s_ and c != "none" and s_[f"{c}_v_used"].notna().any():
            line += f", 선택 v 중앙값 {s_[f'{c}_v_used'].median():.1f} m/s"
        if f"{c}_v_rest" in s_ and c != "none":
            line += f" (휴지기 SGM v 중앙값 {s_[f'{c}_v_rest'].median():.1f})"
        if f"{c}_psd_ratio" in s_:
            line += f", SGM 모델/데이터 PSD 비 중앙값 {s_[f'{c}_psd_ratio'].median():.2f}"
        L.append(line)

    if meta is not None:
        m = next((m for m in sorted(set(full.model)) if m.endswith("+struct_erp")), None)
        if "site" in meta and m and (m, "own") in piv and (m, "shuffled") in piv:
            L += ["", f"## 5. 사이트별 own − shuffled ({m})"]
            d = (piv[(m, "own")] - piv[(m, "shuffled")]).rename("d").reset_index().merge(meta, on="subject")
            for s, g in d.groupby("site"):
                L.append(f"- {s}: {g.d.mean():+.4f} (n = {len(g)})")
        if "Age" in meta:
            mm = subs.merge(meta, on="subject")
            for col, name in (("own_delay_ms", "진입 지연"), ("own_v_used", "전도속도")):
                if col in mm:
                    x = mm.dropna(subset=["Age", col])
                    if len(x) > 5:
                        rho, p = spearmanr(x.Age, x[col])
                        L.append(f"- 나이 vs {name}(own): Spearman ρ = {rho:.3f} (p = {p:.3g}, n = {len(x)})")
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    _figures(full, a.out)


# 요약 그림 생성
def _figures(df, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    for (m, c), g in df.groupby(["model", "condition"]):
        if c not in ("-", "own", "shuffled", "none") or m in ("zero",):
            continue
        st = np.mean([json.loads(s) for s in g.r2_per_step], 0)
        ax.plot(40 + 4 * (np.arange(len(st)) + 1), st, label=f"{m} {c}".strip(" -"), lw=1.2)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("ms after stimulus"); ax.set_ylabel("R²"); ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "figures", "summary.png"), dpi=120)


if __name__ == "__main__":
    main()

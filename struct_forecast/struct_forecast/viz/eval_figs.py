"""평가 결과 그림. 전체 요약은 results.csv, 피험자별 그림은 examples/sub-ID.npz를 쓴다."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .common import COND_COLOR, brain_axial, electrode_xy, plt, save, topomap

BASELINES = ("zero", "persistence", "erp_loo")
CONDS = ("own", "template", "shuffled", "none")


def _load(eval_dir):
    df = pd.read_csv(os.path.join(eval_dir, "results.csv"), dtype={"subject": str})
    return df, df.pivot_table(index="subject", columns=["model", "condition"], values="r2")


def summary_figures(eval_dir, out_dir):
    """전체 요약 그림 4장을 그리고 경로 목록을 반환한다."""
    df, piv = _load(eval_dir)
    out = []
    struct_models = sorted(m for m in df.model.unique() if m.endswith("+struct") or m == "hybrid_original")
    data_models = sorted(m for m in df.model.unique() if m not in BASELINES and m not in struct_models)

    # 1. 방법별 R2
    fig, ax = plt.subplots(figsize=(max(8, 0.55 * len(piv.columns)), 4.5))
    labels, means, sems, colors = [], [], [], []
    for m in list(BASELINES) + data_models + struct_models:
        for c in ("-",) + CONDS:
            if (m, c) in piv:
                v = piv[(m, c)].dropna()
                labels.append(m if c == "-" else f"{m}\n{c}")
                means.append(v.mean()); sems.append(v.std() / np.sqrt(max(len(v), 1))); colors.append(COND_COLOR[c])
    ax.bar(range(len(means)), means, yerr=sems, color=colors, edgecolor="k", lw=0.4)
    ax.set_xticks(range(len(means)), labels, rotation=60, ha="right", fontsize=7)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("R² (subject mean ± sem)")
    ax.set_title(f"40 ms -> 300 ms forecast, n={piv.shape[0]} subjects  (blue=own, light=template, grey=shuffled, red=none)")
    out.append(save(fig, os.path.join(out_dir, "eval_1_methods.png")))

    # 2. 시점별 R2
    fig, ax = plt.subplots(1, max(1, len(struct_models)), figsize=(6 * max(1, len(struct_models)), 4), squeeze=False)
    for i, m in enumerate(struct_models):
        a = ax[0, i]
        base = m.replace("+struct", "")
        curves = [(base, "-")] if (base, "-") in piv and base != m else []
        curves += [(m, c) for c in CONDS if (m, c) in piv]
        for mm, c in curves:
            g = df[(df.model == mm) & (df.condition == c)]
            st = np.mean([json.loads(s) for s in g.r2_per_step], 0)
            a.plot(40 + 4 * (np.arange(len(st)) + 1), st, color=COND_COLOR[c], lw=1.6 if c == "own" else 1.0,
                   label=f"{mm} ({c})" if c != "-" else f"{mm} alone")
        a.axhline(0, color="k", lw=0.6)
        a.set_xlabel("ms after stimulus"); a.set_ylabel("R²"); a.set_title(m); a.legend(fontsize=7)
    out.append(save(fig, os.path.join(out_dir, "eval_2_per_step.png")))

    # 3. 피험자 단위 비교, 개인화
    m = next((x for x in struct_models if x.endswith("+struct")), struct_models[0] if struct_models else None)
    if m:
        fig, ax = plt.subplots(1, 4, figsize=(20, 4.5))
        base = m.replace("+struct", "")
        pairs = [("template", "own vs template"), ("shuffled", "own vs shuffled"), ("none", "own vs none")]
        for a, (b, t) in zip(ax[:3], pairs):
            if (m, "own") in piv and (m, b) in piv:
                x, y = piv[(m, b)], piv[(m, "own")]
                a.scatter(x, y, s=10, color=COND_COLOR[b])
                lo, hi = np.nanmin([x.min(), y.min()]), np.nanmax([x.max(), y.max()])
                a.plot([lo, hi], [lo, hi], "k--", lw=0.6)
                d = (y - x).dropna()
                a.set_xlabel(f"R² {b}"); a.set_ylabel("R² own")
                a.set_title(f"{m}: {t}\nown better {int((d > 0).sum())}/{len(d)}, median Δ {d.median():+.4f}", fontsize=9)
        gd = df.groupby("subject").global_dev.first()
        if (m, "own") in piv and (m, "template") in piv:
            g = piv[(m, "own")] - piv[(m, "template")]
            x = gd.reindex(g.index)
            ok = g.notna() & x.notna()
            ax[3].scatter(x[ok], g[ok], s=10, color=COND_COLOR["own"])
            ax[3].axhline(0, color="k", lw=0.6)
            if ok.sum() >= 5:
                rho, p = spearmanr(x[ok], g[ok])
                ax[3].set_title(f"personal gain vs structural deviation\nSpearman ρ={rho:.2f}, p={p:.3g}", fontsize=9)
            ax[3].set_xlabel("global_dev (deviation from template)"); ax[3].set_ylabel("own − template R²")
        out.append(save(fig, os.path.join(out_dir, "eval_3_paired_personalization.png")))

    # 4. 시작 위치, 구조 추가 이득
    if "hit_top1" in df:
        fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
        loc = df[df.condition.isin(CONDS) & df.model.isin(struct_models[:1])]
        if len(loc):
            g = loc.groupby("condition")[["hit_top1", "hit_top5", "loc_err_mm"]].mean().reindex([c for c in CONDS if c in set(loc.condition)])
            xs = np.arange(len(g))
            ax[0].bar(xs - 0.2, g.hit_top1, 0.4, label="top-1", color=[COND_COLOR[c] for c in g.index], edgecolor="k")
            ax[0].bar(xs + 0.2, g.hit_top5, 0.4, label="top-5", color=[COND_COLOR[c] for c in g.index], alpha=0.5, edgecolor="k")
            ch = df.chance_top1.dropna().mean()
            ax[0].axhline(ch, color="r", ls="--", lw=0.8, label=f"chance top-1 {ch:.2f}")
            ax[0].set_xticks(xs, g.index); ax[0].legend(fontsize=7)
            ax[0].set_title("onset localized in occipital regions")
            ax[1].bar(xs, g.loc_err_mm, color=[COND_COLOR[c] for c in g.index], edgecolor="k")
            ax[1].set_xticks(xs, g.index); ax[1].set_ylabel("mm"); ax[1].set_title("distance to nearest occipital region")
        diffs, labs = [], []
        for mm in struct_models:
            base = mm.replace("+struct", "")
            if mm.endswith("+struct") and (mm, "own") in piv and (base, "-") in piv:
                diffs.append((piv[(mm, "own")] - piv[(base, "-")]).dropna().values); labs.append(f"{base}\n+struct(own) − alone")
        if diffs:
            ax[2].violinplot(diffs, showmedians=True)
            ax[2].set_xticks(range(1, len(labs) + 1), labs, fontsize=7)
            ax[2].axhline(0, color="k", lw=0.6)
            ax[2].set_title("gain from adding structure (per subject)")
        out.append(save(fig, os.path.join(out_dir, "eval_4_localization_gain.png")))
    return out


def subject_figure(npz_path, out_png, conds=CONDS):
    """피험자 1명: 예측 파형, 적합 스펙트럼, 추정 시작 영역, 템플릿 topomap."""
    d = np.load(npz_path, allow_pickle=False)
    sub = os.path.basename(npz_path).replace(".npz", "")
    sf, L, H = float(d["sfreq"]), int(d["L"]), int(d["H"])
    ch = [str(c) for c in d["ch_names"]]
    keys = d.files
    fig = plt.figure(figsize=(18, 11))
    gs = fig.add_gridspec(3, 4)

    # 예측 파형: 템플릿이 큰 채널 3개, 첫 에포크
    G = d["G_expect__own"] if "G_expect__own" in keys else None
    chans = np.argsort(-np.abs(G).mean((0, 1)))[:3] if G is not None else np.arange(3)
    pre, ctx, y = d["pre"][0], d["ctx"][0], d["y"][0]
    t_pre = (np.arange(-pre.shape[0], 0)) / sf * 1000
    t_ctx = np.arange(L) / sf * 1000
    t_fut = (L + np.arange(H)) / sf * 1000
    show = [k for k in keys if k.startswith("pred__") and (k.endswith("__-") or k.endswith("__own") or k.endswith("__shuffled"))
            and "hybrid" not in k]
    for i, c in enumerate(chans):
        a = fig.add_subplot(gs[0, i])
        a.plot(np.r_[t_pre, t_ctx, t_fut], np.r_[pre[:, c], ctx[:, c], y[:, c]], color="k", lw=1.2, label="true")
        a.axvspan(0, L / sf * 1000, color="#ffe8a3", alpha=0.6)
        for k in show:
            _, model, cond = k.split("__")
            a.plot(t_fut, d[k][0][:, c], lw=1.0, color=COND_COLOR.get(cond, "#333"),
                   ls="-" if "+struct" in model else ":", label=f"{model} {cond}".replace(" -", ""))
        a.axvline(0, color="k", lw=0.5)
        a.set_title(f"{ch[c]} (epoch 1)  yellow = observed 40 ms", fontsize=8)
        a.set_xlabel("ms"); a.tick_params(labelsize=7)
        if i == 0:
            a.legend(fontsize=6)

    # 스펙트럼: 데이터와 모델 (채널 평균)
    a = fig.add_subplot(gs[0, 3])
    if "freqs" in keys:
        f = d["freqs"]
        a.semilogy(f, d["psd_data"].mean(1), "k", lw=1.6, label="resting EEG (eyes closed)")
        for c in conds:
            if f"psd_model__{c}" in keys:
                a.semilogy(f, d[f"psd_model__{c}"].mean(1), color=COND_COLOR[c], lw=1,
                           label=f"model {c}  v={float(d[f'v__{c}']):.1f} m/s")
        a.set_xlabel("Hz"); a.set_title("fitted spectrum (channel mean)", fontsize=9); a.legend(fontsize=6)

    # 추정 시작 영역 분포
    C = d["centroids_mm"]
    expect = d["expect"] if "expect" in keys else np.array([], int)
    for i, c in enumerate([c for c in conds if f"k__{c}" in keys][:4]):
        a = fig.add_subplot(gs[1, i])
        cnt = np.bincount(d[f"k__{c}"], minlength=len(C))
        brain_axial(a, C, sizes=10 + 400 * cnt / max(cnt.max(), 1), colors=np.isin(np.arange(len(C)), expect).astype(float),
                    cmap="coolwarm", title=f"{c}: estimated onset regions (red = occipital)\n"
                    f"top-1 hit {np.isin(d[f'k__{c}'], expect).mean():.2f} of {len(d[f'k__{c}'])} epochs")

    # own 템플릿 topomap: 대표 영역 1개, 시점 4개
    xy = electrode_xy(ch)
    if G is not None and xy is not None:
        r = int(np.argmax(np.abs(G).mean((1, 2))))
        labels = [str(x) for x in d["labels"]]
        reg = labels[int(expect[r])] if len(expect) else str(r)
        for i, ms in enumerate([20, 60, 120, 240]):
            a = fig.add_subplot(gs[2, i])
            t = min(int(round(ms / 1000 * sf)), G.shape[1] - 1)
            topomap(a, xy, G[r, t], f"own template from {reg}, {ms} ms")
    elif G is not None:
        a = fig.add_subplot(gs[2, :])
        a.imshow(G[0].T, aspect="auto", cmap="RdBu_r")
        a.set_title("own template (channels × time); topomap needs mne")
    gd = float(d["global_dev"]) if "global_dev" in keys else np.nan
    fig.suptitle(f"{sub}   global_dev={gd:.3f}", fontsize=12)
    return save(fig, out_png)

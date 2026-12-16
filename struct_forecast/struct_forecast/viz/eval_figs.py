# 평가 결과 그림

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from .common import COND_COLOR, brain_axial, electrode_xy, plt, save, topomap

BASELINES = ("zero", "persistence", "erp_loo")
CONDS = ("own", "template", "shuffled", "none")


# 결과 csv 읽기
def _load(eval_dir):
    df = pd.read_csv(os.path.join(eval_dir, "results.csv"), dtype={"subject": str})
    return df, df[~df.model.str.contains("@")]


# 대조 모델 이름
def _raw_of(m):
    return "erp_loo" if m == "struct_erp" else m.replace("+struct_erp", "+erp")


# 시행 수별 곡선 그리기
def _curve(df, m, c):
    g = df[(df.model == m) & (df.condition == c)]
    return np.mean([json.loads(s) for s in g.r2_per_step], 0) if len(g) else None


# 평가 요약 그림 생성
def summary_figures(eval_dir, out_dir):
    df, full = _load(eval_dir)
    piv = full.pivot_table(index="subject", columns=["model", "condition"], values="r2")
    out = []
    serp = sorted(m for m in full.model.unique() if "struct_erp" in m)
    others = sorted(m for m in full.model.unique() if m not in BASELINES and m not in serp)

    fig, ax = plt.subplots(figsize=(max(8, 0.55 * len(piv.columns)), 4.5))
    labels, means, sems, colors = [], [], [], []
    for m in list(BASELINES) + others + serp:
        for c in ("-",) + CONDS:
            if (m, c) in piv:
                v = piv[(m, c)].dropna()
                labels.append(m if c == "-" else f"{m}\n{c}")
                means.append(v.mean()); sems.append(v.std() / np.sqrt(max(len(v), 1))); colors.append(COND_COLOR[c])
    ax.bar(range(len(means)), means, yerr=sems, color=colors, edgecolor="k", lw=0.4)
    ax.set_xticks(range(len(means)), labels, rotation=60, ha="right", fontsize=7)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("R² (subject mean ± sem)")
    ax.set_title(f"40 ms -> 300 ms forecast, n={piv.shape[0]} subjects  (blue=own, grey=shuffled, red=none, black=no structure)")
    out.append(save(fig, os.path.join(out_dir, "eval_1_methods.png")))

    fams = [m for m in serp if m != "struct_erp"] or serp
    fig, ax = plt.subplots(1, max(1, len(fams)), figsize=(6.5 * max(1, len(fams)), 4), squeeze=False)
    for i, m in enumerate(fams):
        a = ax[0, i]
        base = m.replace("+struct_erp", "")
        for mm, c, ls, lab in [(base, "-", ":", f"{base} alone"), (_raw_of(m), "-", "--", f"{_raw_of(m)} (raw ERP)"),
                               (_raw_of(m).replace("+erp", "+erp_shrink"), "-", "-.", "shrunk ERP")] + \
                [(m, c, "-", f"{m} ({c})") for c in CONDS]:
            st = _curve(full, mm, c)
            if st is not None:
                a.plot(40 + 4 * (np.arange(len(st)) + 1), st, color=COND_COLOR[c], ls=ls,
                       lw=1.6 if c == "own" else 1.0, label=lab)
        a.axhline(0, color="k", lw=0.6)
        a.set_xlabel("ms after stimulus"); a.set_ylabel("R²"); a.set_title(m); a.legend(fontsize=7)
    out.append(save(fig, os.path.join(out_dir, "eval_2_per_step.png")))

    m = fams[0] if fams else None
    if m:
        fig, ax = plt.subplots(1, 4, figsize=(20, 4.5))
        pairs = [(m, "shuffled", "own vs shuffled"), (m, "none", "own vs none"), (m, "raw", "own vs raw ERP")]
        for a, (mm, b, t) in zip(ax[:3], pairs):
            xk = (_raw_of(mm), "-") if b == "raw" else (mm, b)
            if (mm, "own") in piv and xk in piv:
                x, y = piv[xk], piv[(mm, "own")]
                a.scatter(x, y, s=10, color=COND_COLOR.get(b, "#333"))
                lo, hi = np.nanmin([x.min(), y.min()]), np.nanmax([x.max(), y.max()])
                a.plot([lo, hi], [lo, hi], "k--", lw=0.6)
                d = (y - x).dropna()
                a.set_xlabel(f"R² {b}"); a.set_ylabel("R² own")
                a.set_title(f"{mm}: {t}\nown better {int((d > 0).sum())}/{len(d)}, median Δ {d.median():+.4f}", fontsize=9)
        shot = df[df.model.str.contains("@")].copy()
        if len(shot):
            shot["n"] = shot.model.str.split("@").str[1].astype(int)
            shot["fam"] = shot.model.str.split("@").str[0]
            raw = _raw_of(m)
            shr = raw.replace("+erp", "+erp_shrink") if raw != "erp_loo" else "erp_shrink"
            for fam, c, ls, lab in [(raw, "-", "--", "raw ERP"), (shr, "-", ":", "shrunk ERP (no structure)")] + \
                    [(m, c, "-", c) for c in CONDS]:
                g = shot[(shot.fam == fam) & (shot.condition == c)].groupby("n").r2.agg(["mean", "sem"])
                if len(g):
                    ax[3].errorbar(g.index, g["mean"], yerr=g["sem"].fillna(0), color=COND_COLOR[c], ls=ls,
                                   marker="o", ms=4, capsize=2, label=lab)
            ax[3].set_xscale("log"); ax[3].set_xlabel("trials used for ERP"); ax[3].set_ylabel("R² on remaining trials")
            ax[3].set_title(f"{m}: few-trial ERP", fontsize=9); ax[3].legend(fontsize=7)
        out.append(save(fig, os.path.join(out_dir, "eval_3_paired_fewshot.png")))

    if "delay_ms" in full:
        fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
        loc = full[full.condition.isin(CONDS) & (full.model == "struct_erp")]
        if "occ_frac" not in loc or loc.occ_frac.isna().all():
            ax[0].text(0.5, 0.5, "entry fixed to occipital\n(no localization metric)", ha="center", va="center")
            ax[0].set_axis_off()
            loc_bar = False
        else:
            loc_bar = True
        if len(loc):
            g = loc.groupby("condition")[["delay_ms"]].mean().reindex([c for c in CONDS if c in set(loc.condition)])
            if loc_bar:
                go = loc.groupby("condition").occ_frac.mean().reindex(g.index)
                xs = np.arange(len(go))
                ax[0].bar(xs, go.values, color=[COND_COLOR[c] for c in go.index], edgecolor="k")
                ch = full.chance_occ.dropna().mean()
                ax[0].axhline(ch, color="r", ls="--", lw=0.8, label=f"chance {ch:.2f}")
                ax[0].set_xticks(xs, go.index); ax[0].legend(fontsize=7)
                ax[0].set_title("share of structural coefficient energy in occipital regions")
            for c in g.index:
                v = loc[loc.condition == c].delay_ms.dropna()
                ax[1].hist(v, bins=np.arange(0, 141, 20) - 10, alpha=0.5, color=COND_COLOR[c], label=c)
            ax[1].set_xlabel("estimated cortical entry delay (ms)"); ax[1].legend(fontsize=7)
            ax[1].set_title("entry delay per subject")
        diffs, labs = [], []
        for mm in serp:
            if (mm, "own") in piv and (_raw_of(mm), "-") in piv:
                diffs.append((piv[(mm, "own")] - piv[(_raw_of(mm), "-")]).dropna().values)
                labs.append(f"{mm}(own)\n− {_raw_of(mm)}")
        if diffs:
            ax[2].violinplot(diffs, showmedians=True)
            ax[2].set_xticks(range(1, len(labs) + 1), labs, fontsize=7)
            ax[2].axhline(0, color="k", lw=0.6)
            ax[2].set_title("gain from structural constraint (per subject)")
        out.append(save(fig, os.path.join(out_dir, "eval_4_localization_gain.png")))
    return out


# 대상자별 평가 그림 생성
def subject_figure(npz_path, out_png, conds=CONDS):
    d = np.load(npz_path, allow_pickle=False)
    sub = os.path.basename(npz_path).replace(".npz", "")
    sf, L, H = float(d["sfreq"]), int(d["L"]), int(d["H"])
    ch = [str(c) for c in d["ch_names"]]
    keys = d.files
    conds = [c for c in conds if f"erp_hat__{c}" in keys]
    E = d["erp_mean"] if "erp_mean" in keys else None
    fig = plt.figure(figsize=(18, 11))
    gs = fig.add_gridspec(3, 4)

    chans = np.argsort(-np.abs(E[L:]).mean(0))[:3] if E is not None else np.arange(3)
    pre, ctx, y = d["pre"][0], d["ctx"][0], d["y"][0]
    t_pre = (np.arange(-pre.shape[0], 0)) / sf * 1000
    t_ctx = np.arange(L) / sf * 1000
    t_fut = (L + np.arange(H)) / sf * 1000
    show = [k for k in keys if k.startswith("pred__") and (k.endswith("__-") or k.endswith("__own") or k.endswith("__shuffled"))]
    for i, c in enumerate(chans[:2]):
        a = fig.add_subplot(gs[0, i])
        a.plot(np.r_[t_pre, t_ctx, t_fut], np.r_[pre[:, c], ctx[:, c], y[:, c]], color="k", lw=1.2, label="true")
        a.axvspan(0, L / sf * 1000, color="#ffe8a3", alpha=0.6)
        for k in show:
            _, model, cond = k.split("__")
            ls = "-" if "struct_erp" in model else "--" if model.endswith("+erp") else ":"
            a.plot(t_fut, d[k][0][:, c], lw=1.0, color=COND_COLOR.get(cond, "#333"), ls=ls,
                   label=f"{model} {cond}".replace(" -", ""))
        a.axvline(0, color="k", lw=0.5)
        a.set_title(f"{ch[c]} (epoch 1)  yellow = observed 40 ms", fontsize=8)
        a.set_xlabel("ms"); a.tick_params(labelsize=7)
        if i == 0:
            a.legend(fontsize=6)

    a = fig.add_subplot(gs[0, 2])
    if E is not None:
        t_all = np.arange(E.shape[0]) / sf * 1000
        a.plot(t_all, E.std(1), "k", lw=1.6, label="ERP (all trials)")
        for c in conds:
            a.plot(t_all, d[f"erp_hat__{c}"].std(1), color=COND_COLOR[c], lw=1.0,
                   label=f"structural fit {c}, entry {float(d[f'delay_ms__{c}']):.0f} ms")
        a.axvspan(0, L / sf * 1000, color="#ffe8a3", alpha=0.6)
        a.set_xlabel("ms after stimulus"); a.set_ylabel("GFP"); a.legend(fontsize=6)
        a.set_title("ERP vs structure-constrained ERP", fontsize=9)

    a = fig.add_subplot(gs[0, 3])
    if "freqs" in keys:
        f = d["freqs"]
        a.semilogy(f, d["psd_data"].mean(1), "k", lw=1.6, label="resting EEG (eyes closed)")
        for c in conds:
            if f"psd_model__{c}" in keys:
                a.semilogy(f, d[f"psd_model__{c}"].mean(1), color=COND_COLOR[c], lw=1,
                           label=f"model {c}  v={float(d[f'v__{c}']):.1f} m/s")
        a.set_xlabel("Hz"); a.set_title("fitted spectrum (mean over top PCs)", fontsize=9); a.legend(fontsize=6)

    C = d["centroids_mm"]
    expect = d["expect"] if "expect" in keys else np.array([], int)
    for i, c in enumerate(conds[:4]):
        a = fig.add_subplot(gs[1, i])
        en = d[f"region_energy__{c}"]
        brain_axial(a, C, sizes=10 + 400 * en / max(en.max(), 1e-12), colors=np.isin(np.arange(len(C)), expect).astype(float),
                    cmap="coolwarm", title=f"{c}: structural coefficient energy (red = occipital)\n"
                    f"occipital share {en[expect].sum():.2f}")

    xy = electrode_xy(ch)
    if E is not None and xy is not None:
        tp = L + int(np.argmax(E[L:].std(1)))
        ms = tp / sf * 1000
        maps = [("ERP", E[tp])] + [(f"structural fit {c}", d[f"erp_hat__{c}"][tp]) for c in conds]
        vl = float(np.abs(E[tp]).max())
        for i, (lab, v) in enumerate(maps[:4]):
            topomap(fig.add_subplot(gs[2, i]), xy, v, f"{lab}, {ms:.0f} ms", vlim=vl)
    gd = float(d["global_dev"]) if "global_dev" in keys else np.nan
    fig.suptitle(f"{sub}   global_dev={gd:.3f}", fontsize=12)
    return save(fig, out_png)

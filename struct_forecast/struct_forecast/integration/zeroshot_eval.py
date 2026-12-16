# 대상자 간(zero-shot) 평가

from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from ..dynamics.propagation import event_templates
from ..structure.atlas import OCCIPITAL, region_index
from ..structure.prior import StructuralPrior
from .data_models import TeamAR
from .run_task_eval import aligned_K
from .struct_erp import combine as se_combine
from .team_io import TeamRepo


# 대상자 목록 읽기
def read_list(x):
    if x is None:
        return None
    if os.path.exists(x):
        return [l.split()[0].replace("sub-", "") for l in open(x) if l.strip() and not l.startswith("#")]
    return [s.replace("sub-", "") for s in x.split(",") if s]


# 나이 읽기
def load_ages(hbn=None, ages_csv=None):
    files = []
    if ages_csv:
        files.append(ages_csv)
    if hbn:
        for depth in ("*", "*/*", "*/*/*"):
            files += glob.glob(os.path.join(hbn, depth, "participants.tsv"))
        files += glob.glob(os.path.join(hbn, "participants.tsv"))
    out = {}
    for f in files:
        try:
            d = pd.read_csv(f, sep=None, engine="python")
        except Exception:
            continue
        cols = {c.lower(): c for c in d.columns}
        pid = cols.get("participant_id") or cols.get("sub") or cols.get("subject")
        age = cols.get("age")
        if pid and age:
            for p, a in zip(d[pid].astype(str), pd.to_numeric(d[age], errors="coerce")):
                if np.isfinite(a):
                    out[p.replace("sub-", "")] = float(a)
    return out


# 사이트 읽기
def load_sites(path):
    if not path:
        return {}
    d = pd.read_csv(path, sep=None, engine="python")
    cols = {c.lower(): c for c in d.columns}
    pid, site = cols.get("sub") or cols.get("participant_id"), cols.get("mri_site") or cols.get("site")
    return {str(p).replace("sub-", ""): str(s) for p, s in zip(d[pid], d[site])} if pid and site else {}


# 대상자별 기저 그람 저장
class Bases:
    # 대상자, 조건, v별 그람 계산
    def __init__(self, a, fs, T, entry):
        self.a, self.fs, self.T, self.entry = a, fs, T, entry
        self.delays = sorted({int(round(d / 1000 * fs)) for d in a.delays_ms if round(d / 1000 * fs) < T})

    # 기저 행렬 재생성
    def X(self, W, Lm, K, v, coupled=True):
        a = self.a
        blocks = []
        for f in a.f_local:
            G = event_templates(W, Lm, K, v, self.fs, self.T, a.tau, a.gain if coupled else 0.0, 0.01,
                                regions=self.entry, f_local=f)
            G = G / (np.linalg.norm(G.reshape(len(G), -1), axis=1)[:, None, None] + 1e-12)
            for d in self.delays:
                S = np.zeros_like(G)
                S[:, d:] = G[:, :self.T - d]
                blocks.append(S.reshape(len(S), -1))
        return np.concatenate(blocks)


# 릿지 해 계산
def ridge_solve(G, h, lam_rel):
    lam = lam_rel * np.trace(G) / len(G)
    return np.linalg.solve(G + lam * np.eye(len(G)), h)


# 제곱오차 합 계산
def sse(Gj, hj, ee, b):
    return ee - 2 * b @ hj + b @ Gj @ b


# ERP R², 지형 상관, 잠복기 오차 계산
def erp_metrics(e, p, L, fs):
    E, P = e[L:], p[L:]
    r2 = 1 - np.sum((E - P) ** 2) / max(np.sum(E ** 2), 1e-12)
    g_e, g_p = E.std(1), P.std(1)
    lo = max(0, int(round((0.06 * fs))) - L)
    te = lo + int(np.argmax(g_e[lo:]))
    tp = lo + int(np.argmax(g_p[lo:])) if np.any(g_p[lo:] > 0) else te
    topo = np.corrcoef(E[te], P[te])[0, 1] if np.std(P[te]) > 0 else np.nan
    return {"erp_r2": float(r2), "topo_r": float(topo), "lat_err_ms": abs(tp - te) / fs * 1000}


# 대응 Wilcoxon 검정
def wtest(d):
    d = pd.Series(d).dropna()
    p = wilcoxon(d).pvalue if len(d) >= 5 and np.any(d != 0) else np.nan
    return f"{d.mean():+.4f} | {d.median():+.4f} | {int((d > 0).sum())}/{len(d)} | {p:.3g}"


# 거리 행렬 상삼각 추출
def upper(M):
    iu = np.triu_indices(len(M), 1)
    return M[iu]


# 부분 Mantel 검정
def mantel_partial(Ds, De, covs, n_perm, rng):
    # 공변량 거리 회귀 잔차
    def resid(D):
        y = upper(D)
        if not covs:
            return y - y.mean()
        Xc = np.column_stack([np.ones_like(y)] + [upper(C) for C in covs])
        return y - Xc @ np.linalg.lstsq(Xc, y, rcond=None)[0]
    re = resid(De)
    r0 = np.corrcoef(resid(Ds), re)[0, 1]
    n, cnt = len(Ds), 0
    for _ in range(n_perm):
        pi = rng.permutation(n)
        if np.corrcoef(resid(Ds[np.ix_(pi, pi)]), re)[0, 1] >= r0:
            cnt += 1
    return float(r0), (cnt + 1) / (n_perm + 1)


# LOSO 평가 반복
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--team-root", required=True)
    ap.add_argument("--team-config", default="configs/task.yaml")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--subjects", default=None, help="대상자 목록 파일 또는 쉼표 목록. 없으면 manifest와 과제 에포크가 다 있는 사람 전부")
    ap.add_argument("--hbn", default=None, help="participants.tsv를 찾을 HBN 폴더 (나이)")
    ap.add_argument("--ages", default=None, help="participant_id, age 열이 있는 csv/tsv (선택)")
    ap.add_argument("--sites", default=None, help="sub, mri_site 열이 있는 표 (예: hbn_check.tsv)")
    ap.add_argument("--out", default="zeroshot")
    ap.add_argument("--context-ms", type=float, default=40.0)
    ap.add_argument("--horizon-ms", type=float, default=300.0)
    ap.add_argument("--reject-z", type=float, default=8.0)
    ap.add_argument("--order", type=int, default=10)
    ap.add_argument("--fit-sec", type=float, default=60.0)
    ap.add_argument("--entry", default="occipital", choices=["occipital", "all"])
    ap.add_argument("--delays-ms", default="20,40,60,80,100,120")
    ap.add_argument("--f-local", default="0,6,10")
    ap.add_argument("--v-grid", default="3,5,7,10,15,20")
    ap.add_argument("--ridge", default="0.001,0.01,0.1,1,10")
    ap.add_argument("--tau", type=float, default=0.075)
    ap.add_argument("--gain", type=float, default=0.86)
    ap.add_argument("--swaps", type=int, default=5, help="phys_swap에서 다른 사람 연결로 바꿔 넣는 횟수")
    ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    a.delays_ms = [float(x) for x in a.delays_ms.split(",")]
    a.f_local = [float(x) for x in a.f_local.split(",")]
    a.v_grid = [float(x) for x in a.v_grid.split(",")]
    a.ridge = [float(x) for x in a.ridge.split(",")]
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=1)
    rng = np.random.default_rng(a.seed)

    team = TeamRepo(a.team_root, a.team_config)
    sf = team.sfreq
    L, H = int(round(a.context_ms / 1000 * sf)), int(round(a.horizon_ms / 1000 * sf))
    T = L + H
    man = pd.read_csv(a.manifest, dtype={"subject": str})
    man["subject"] = man.subject.str.replace("sub-", "", regex=False)
    prior_path = dict(zip(man.subject, man.prior))
    have_ep = {p.stem.replace("sub-", "") for p in team.task_epochs.glob("sub-*.npz")}
    want = read_list(a.subjects) or sorted(prior_path)
    subs = [s for s in want if s in prior_path and s in have_ep]
    print(f"목록 {len(want)}명 -> 구조와 과제 에포크 둘 다 있음 {len(subs)}명")
    ages, sites = load_ages(a.hbn, a.ages), load_sites(a.sites)
    print(f"나이 찾음 {sum(s in ages for s in subs)}명, 사이트 찾음 {sum(s in sites for s in subs)}명")

    D, ch0 = {}, None
    for s in subs:
        t0 = time.time()
        ep = team.epochs(s, L, H, a.reject_z)
        segs, rch = team.rest(s, None)
        if ep is None or len(ep["ctx"]) < 10 or segs is None:
            print(f"  sub-{s}: 에포크 부족 또는 휴지기 없음 -> 제외")
            continue
        if ch0 is None:
            ch0 = ep["ch_names"]
        if ep["ch_names"] != ch0 or rch != ch0:
            print(f"  sub-{s}: 채널 순서 다름 -> 제외")
            continue
        pr = StructuralPrior.load(prior_path[s])
        if not pr.qc.get("pass", True):
            print(f"  sub-{s}: 구조 QC 불통과 -> 제외")
            continue
        Yf = np.concatenate([ep["ctx"], ep["y"]], 1).astype(np.float64)
        D[s] = {"prior": pr, "ctx": ep["ctx"], "y": ep["y"], "erp": Yf.mean(0),
                "erp_a": Yf[0::2].mean(0), "erp_b": Yf[1::2].mean(0), "n": len(Yf),
                "K": aligned_K(pr, ep["ch_names"], ep["ch_std"]),
                "ar": TeamAR(team, segs, sf, H, order=a.order, fit_sec=a.fit_sec)}
        print(f"  sub-{s}: 에포크 {len(Yf)} ({time.time() - t0:.0f}s)", flush=True)
    S = sorted(D)
    n = len(S)
    if n < 8:
        raise SystemExit(f"[error] 대상자 {n}명. 최소 8명, 권장 20명 이상")
    E = np.stack([D[s]["erp"] for s in S])
    Ef = E[:, L:].reshape(n, -1)
    age = np.array([ages.get(s, np.nan) for s in S])
    site = np.array([sites.get(s, "?") for s in S])

    Wv = np.stack([upper(D[s]["prior"].W) for s in S])
    Wz = (Wv - Wv.mean(1, keepdims=True)) / (Wv.std(1, keepdims=True) + 1e-12)
    SIM = Wz @ Wz.T / Wz.shape[1]

    # 가중 평균 ERP
    def wmean(w, idx):
        w = np.where(np.isfinite(w), w, 0.0)
        return (w[:, None] * Ef[idx]).sum(0) / w.sum() if w.sum() > 0 else Ef[idx].mean(0)

    # 대상자 유사도 가중치
    def kern(i, idx, h, tau, use_age, use_struct):
        w = np.ones(len(idx))
        if use_age and np.isfinite(age[i]) and h is not None:
            w = w * np.exp(-0.5 * ((age[idx] - age[i]) / h) ** 2)
        if use_struct and tau is not None:
            z = SIM[i, idx] / tau
            w = w * np.exp(z - z.max())
        return w

    H_GRID, TAU_GRID = [1.0, 2.0, 3.0, 5.0], [0.02, 0.05, 0.1, 0.2, 0.5]

    # 가중치 상위 대상자 선택
    def pick(train, use_age, use_struct):
        best, arg = np.inf, (None, None)
        for h in (H_GRID if use_age else [None]):
            for tau in (TAU_GRID if use_struct else [None]):
                err = 0.0
                for i in train:
                    idx = np.array([j for j in train if j != i])
                    err += np.sum((Ef[i] - wmean(kern(i, idx, h, tau, use_age, use_struct), idx)) ** 2)
                if err < best:
                    best, arg = err, (h, tau)
        return arg

    has_age = np.isfinite(age).sum() >= n // 2
    preds = {m: np.zeros_like(Ef) for m in ("group", "site", "struct") + (("age", "age_struct") if has_age else ())}
    chosen = []
    for i in range(n):
        tr = [j for j in range(n) if j != i]
        idx = np.array(tr)
        preds["group"][i] = Ef[idx].mean(0)
        same = idx[site[idx] == site[i]] if site[i] != "?" else np.array([], int)
        preds["site"][i] = Ef[same].mean(0) if len(same) >= 2 else Ef[idx].mean(0)
        _, tau = pick(tr, False, True)
        preds["struct"][i] = wmean(kern(i, idx, None, tau, False, True), idx)
        rec = {"subject": S[i], "tau_struct": tau}
        if has_age:
            h, _ = pick(tr, True, False)
            preds["age"][i] = wmean(kern(i, idx, h, None, True, False), idx)
            h2, tau2 = pick(tr, True, True)
            preds["age_struct"][i] = wmean(kern(i, idx, h2, tau2, True, True), idx)
            rec.update({"h_age": h, "h_age_struct": h2, "tau_age_struct": tau2})
        chosen.append(rec)
        print(f"  가중 평균 {i + 1}/{n}", end="\r", flush=True)
    print()

    entry = np.asarray(region_index(D[S[0]]["prior"].labels, OCCIPITAL)) if a.entry == "occipital" \
        else np.arange(len(D[S[0]]["prior"].labels))
    bases = Bases(a, sf, T, entry)
    ee = np.array([np.sum(D[s]["erp"] ** 2) for s in S])
    conds = ["own", "template", "shuffled", "none"]
    has_tpl = all(D[s]["prior"].W_template is not None for s in S)
    if not has_tpl:
        conds.remove("template")
        print("  템플릿 없음 -> phys_template 생략")
    GH = {}
    for c in conds:
        for v in ([6.0] if c == "none" else a.v_grid):
            Gs, hs = [], []
            for s in S:
                vw = D[s]["prior"].view(c, seed=a.seed)
                X = bases.X(vw.W, vw.L_m, D[s]["K"], v, coupled=(c != "none"))
                Gs.append(X @ X.T)
                hs.append(X @ D[s]["erp"].ravel())
            GH[(c, v)] = (np.stack(Gs), np.stack(hs))
            print(f"  기저 {c} v={v}", flush=True)

    # 학습군 k-fold로 v, 릿지 선택과 적합
    def fit_phys(c, train, inner_folds=5):
        best, arg = np.inf, None
        folds = np.array_split(np.array(train), min(inner_folds, len(train)))
        for v in ([6.0] if c == "none" else a.v_grid):
            G, h = GH[(c, v)]
            for lr in a.ridge:
                err = 0.0
                for f in folds:
                    t2 = [j for j in train if j not in set(f)]
                    b = ridge_solve(G[t2].sum(0), h[t2].sum(0), lr)
                    err += sum(sse(G[j], h[j], ee[j], b) for j in f)
                if err < best:
                    best, arg = err, (v, lr)
        v, lr = arg
        G, h = GH[(c, v)]
        return v, lr, ridge_solve(G[train].sum(0), h[train].sum(0), lr)

    phys_info = []
    for c in conds:
        preds[f"phys_{c}"] = np.zeros_like(Ef)
    preds["phys_swap"] = np.zeros_like(Ef)
    for i in range(n):
        tr = [j for j in range(n) if j != i]
        s = S[i]
        for c in conds:
            v, lr, b = fit_phys(c, tr)
            vw = D[s]["prior"].view(c, seed=a.seed)
            X = bases.X(vw.W, vw.L_m, D[s]["K"], v, coupled=(c != "none"))
            preds[f"phys_{c}"][i] = (b @ X).reshape(T, -1)[L:].ravel()
            phys_info.append({"subject": s, "cond": c, "v": v, "ridge": lr})
            if c == "own":
                others = rng.choice(tr, size=min(a.swaps, len(tr)), replace=False)
                acc = 0.0
                for j in others:
                    vj = D[S[j]]["prior"].view("own")
                    acc = acc + (b @ bases.X(vj.W, vj.L_m, D[s]["K"], v)).reshape(T, -1)[L:].ravel()
                preds["phys_swap"][i] = acc / len(others)
        print(f"  전파 모델 {i + 1}/{n}", end="\r", flush=True)
    print()

    rows = []
    for i, s in enumerate(S):
        d = D[s]
        P0 = d["ar"].predict(d["ctx"])
        ceil = erp_metrics(d["erp_b"], d["erp_a"], L, sf)["erp_r2"]
        for m, P in preds.items():
            p = np.zeros((T, Ef.shape[1] // H))
            p[L:] = P[i].reshape(H, -1)
            Pt = se_combine(d["ar"], d["ctx"], p[None], L, P0)
            sc = team.scores(Pt, d["y"])
            ev = team.scores(Pt - P0, d["y"] - P0)["r2"]
            rows.append({"subject": s, "model": m, "age": age[i], "site": site[i], "n_epochs": d["n"],
                         "ceiling": ceil, **erp_metrics(d["erp"], p, L, sf),
                         "trial_r2": sc["r2"], "event_r2": ev})
        sc0 = team.scores(P0, d["y"])
        rows.append({"subject": s, "model": "ar_only", "age": age[i], "site": site[i], "n_epochs": d["n"],
                     "ceiling": ceil, "erp_r2": 0.0, "topo_r": np.nan, "lat_err_ms": np.nan,
                     "trial_r2": sc0["r2"], "event_r2": 0.0})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "results.csv"), index=False)
    pd.DataFrame(chosen).to_csv(os.path.join(a.out, "chosen_weights.csv"), index=False)
    pd.DataFrame(phys_info).to_csv(os.path.join(a.out, "chosen_phys.csv"), index=False)

    tau_mode = pd.Series([c["tau_struct"] for c in chosen]).mode().iloc[0]

    # 구조 조건 예측 채점
    def struct_score(SIMp):
        r = []
        for i in range(n):
            idx = np.array([j for j in range(n) if j != i])
            z = SIMp[i, idx] / tau_mode
            w = np.exp(z - z.max())
            p = (w[:, None] * Ef[idx]).sum(0) / w.sum()
            r.append(1 - np.sum((Ef[i] - p) ** 2) / np.sum(Ef[i] ** 2))
        return np.mean(r)
    r_obs, cnt = struct_score(SIM), 0
    for _ in range(a.n_perm):
        pi = rng.permutation(n)
        if struct_score(SIM[np.ix_(pi, pi)]) >= r_obs:
            cnt += 1
    p_perm = (cnt + 1) / (a.n_perm + 1)

    Ez = (Ef - Ef.mean(1, keepdims=True)) / (Ef.std(1, keepdims=True) + 1e-12)
    D_erp = 1 - Ez @ Ez.T / Ez.shape[1]
    D_str = 1 - SIM
    covs = []
    if has_age:
        ag = np.where(np.isfinite(age), age, np.nanmean(age))
        covs.append(np.abs(ag[:, None] - ag[None]))
    if (site != "?").any():
        covs.append((site[:, None] != site[None]).astype(float))
    m_raw = mantel_partial(D_str, D_erp, [], a.n_perm, rng)
    m_par = mantel_partial(D_str, D_erp, covs, a.n_perm, rng)
    m_age = mantel_partial(covs[0], D_erp, covs[1:], a.n_perm, rng) if has_age else (np.nan, np.nan)

    piv = {k: df.pivot_table(index="subject", columns="model", values=k) for k in ("erp_r2", "trial_r2", "topo_r")}
    order = [m for m in ["ar_only", "group", "site", "age", "struct", "age_struct", "phys_none", "phys_template",
                         "phys_shuffled", "phys_own", "phys_swap"] if m in piv["erp_r2"]]
    Ls = ["# 대상자 간(zero-shot) 평가: 그 사람의 시행 없이 반응 예측", "",
          f"- 대상자 {n}명, 나이 있음 {int(np.isfinite(age).sum())}명, 사이트 {dict(pd.Series(site).value_counts())}",
          f"- 측정 한계(홀짝 ERP끼리 erp_r2) 평균 {df.groupby('subject').ceiling.first().mean():.3f}", "",
          "## 1. 방법별 (피험자 평균)", "",
          "| 방법 | ERP R² | 정점 두피 상관 | 정점 지연 오차 ms | 시행 R² (AR+ERP) | 사건 성분 R² |", "|---|---|---|---|---|---|"]
    g = df.groupby("model")[["erp_r2", "topo_r", "lat_err_ms", "trial_r2", "event_r2"]].mean()
    for m in order:
        r = g.loc[m]
        Ls.append(f"| {m} | {r.erp_r2:+.4f} | {r.topo_r:+.3f} | {r.lat_err_ms:.0f} | {r.trial_r2:+.4f} | {r.event_r2:+.4f} |")
    Ls += ["", "## 2. 대응 비교 (ERP R², 평균 차 | 중앙값 차 | 앞선 피험자 | Wilcoxon p)", "",
           "| 비교 | ERP R² | 시행 R² |", "|---|---|---|"]
    pairs = [("struct", "group"), ("age", "group"), ("age_struct", "age"), ("site", "group"),
             ("phys_own", "group"), ("phys_own", "phys_none"), ("phys_own", "phys_shuffled"),
             ("phys_own", "phys_template"), ("phys_own", "phys_swap"), ("phys_template", "group")]
    for x, y_ in pairs:
        if x in piv["erp_r2"] and y_ in piv["erp_r2"]:
            Ls.append(f"| {x} − {y_} | {wtest(piv['erp_r2'][x] - piv['erp_r2'][y_])} | "
                      f"{wtest(piv['trial_r2'][x] - piv['trial_r2'][y_])} |")
    Ls += ["", "## 3. 구조와 반응의 관계", "",
           f"- 구조 유사도 가중(struct) 순열 검정: 평균 ERP R² {r_obs:+.4f}, p = {p_perm:.3g} "
           f"(대상자-구조 짝을 {a.n_perm}번 섞음, 온도 {tau_mode})",
           f"- Mantel (구조 거리 vs 반응 거리): r = {m_raw[0]:+.3f}, p = {m_raw[1]:.3g}",
           f"- Mantel, 나이 차·사이트 차 통제: r = {m_par[0]:+.3f}, p = {m_par[1]:.3g}",
           f"- 참고: 나이 차 vs 반응 거리 (사이트 통제): r = {m_age[0]:+.3f}, p = {m_age[1]:.3g}", "",
           "## 4. 읽는 법", "",
           "- 구조가 개인차를 설명한다고 말하려면: phys_own > phys_swap, phys_shuffled, 그리고 age_struct > age,"
           " 통제한 Mantel이 유의해야 한다.",
           "- group, age만으로 충분하면 구조의 추가 몫이 없다는 뜻이다.",
           "- 측정 한계가 낮으면(시행 수 부족) 어떤 방법도 ERP R²가 그 위로 오를 수 없다."]
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(Ls) + "\n")
    print("\n".join(Ls))
    _figure(df, D_str, D_erp, order, a.out)


# zero-shot 결과 그림
def _figure(df, D_str, D_erp, order, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.5))
    g = df[df.model.isin(order)]
    for k, a_ in zip(("erp_r2", "trial_r2"), ax[:2]):
        m = g.groupby("model")[k].agg(["mean", "sem"]).reindex(order)
        a_.bar(range(len(m)), m["mean"], yerr=m["sem"], color="#8aa", edgecolor="k")
        a_.set_xticks(range(len(m)), m.index, rotation=50, ha="right", fontsize=8)
        a_.axhline(0, color="k", lw=0.6)
        a_.set_title(f"{k} (subject mean ± sem)")
    iu = np.triu_indices(len(D_str), 1)
    ax[2].scatter(D_str[iu], D_erp[iu], s=6, alpha=0.6)
    ax[2].set_xlabel("structural distance (1 - r)")
    ax[2].set_ylabel("ERP distance (1 - r)")
    ax[2].set_title("subject pairs")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "zeroshot.png"), dpi=120)


if __name__ == "__main__":
    main()

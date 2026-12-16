# 분할, 합의 템플릿, 구조 편차, 이상치

from __future__ import annotations

import numpy as np

from .connectome import preprocess, spectral_normalize


# 사이트 비율 유지 분할
def split_subjects(subjects, site=None, ratios=(0.7, 0.15, 0.15), seed=0) -> dict:
    rng = np.random.default_rng(seed)
    subjects = np.asarray(subjects)
    site = np.asarray(site) if site is not None else np.array(["all"] * len(subjects))
    out = {}
    for s in np.unique(site):
        idx = rng.permutation(np.where(site == s)[0])
        n_tr = int(round(ratios[0] * len(idx)))
        n_va = int(round(ratios[1] * len(idx)))
        for j, i in enumerate(idx):
            out[str(subjects[i])] = "train" if j < n_tr else ("val" if j < n_tr + n_va else "test")
    return out


# 합의 템플릿 생성
def consensus_template(W_raws, L_mms, frac=0.5, log=True):
    P = np.stack([preprocess(W, log=log) for W in W_raws])
    present = np.stack([W > 0 for W in W_raws])
    keep = present.mean(0) >= frac
    np.fill_diagonal(keep, False)
    W_t = np.where(keep, P.mean(0), 0.0)
    Ls = np.stack(L_mms)
    with np.errstate(invalid="ignore"):
        L_t = np.where(present.sum(0) > 0, (Ls * present).sum(0) / np.maximum(present.sum(0), 1), 0.0)
    L_t = np.where(keep, L_t, 0.0)
    return spectral_normalize(W_t), L_t, keep


# 엣지별 평균, 표준편차 계산
def edge_stats(W_raws, keep, log=True):
    P = np.stack([preprocess(W, log=log) for W in W_raws])
    mu, sd = P.mean(0), P.std(0)
    sd = np.where(keep, np.maximum(sd, np.percentile(sd[keep], 10) if keep.any() else 1e-3), 1.0)
    return mu, sd


# 템플릿 대비 구조 편차 계산
def deviation(W_raw, mu, sd, keep, log=True):
    P = preprocess(W_raw, log=log)
    z = np.where(keep, (P - mu) / sd, 0.0)
    deg = keep.sum(1)
    node = np.where(deg > 0, np.abs(z).sum(1) / np.maximum(deg, 1), 0.0)
    iu = np.triu_indices_from(z, 1)
    k = keep[iu]
    return z, node, float(np.abs(z[iu][k]).mean()) if k.any() else 0.0


# 중앙값, MAD 기준 이상치 확인
def robust_outliers(values: dict, z_thr=3.0) -> dict:
    out = {}
    for k, v in values.items():
        v = np.asarray(v, float)
        med = np.nanmedian(v)
        mad = np.nanmedian(np.abs(v - med)) * 1.4826 + 1e-12
        out[k] = np.abs(v - med) / mad > z_thr
    return out

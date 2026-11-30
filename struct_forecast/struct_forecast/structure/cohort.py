"""코호트 단계: 분할, 합의 템플릿, 구조 편차, 이상치."""
from __future__ import annotations

import numpy as np

from .connectome import preprocess, spectral_normalize


def split_subjects(subjects, site=None, ratios=(0.7, 0.15, 0.15), seed=0) -> dict:
    """피험자 단위 분할. site가 있으면 사이트별로 비율을 맞춘다."""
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


def consensus_template(W_raws, L_mms, frac=0.5, log=True):
    """train 피험자로 합의 템플릿을 만든다.

    W_t는 frac 이상의 피험자에 있는 엣지의 전처리 가중치 평균이다.
    L_t는 엣지가 있는 피험자들의 평균 길이(mm)다.
    """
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


def edge_stats(W_raws, keep, log=True):
    """합의 엣지별 전처리 가중치의 평균과 표준편차. 엣지가 없으면 0으로 넣는다."""
    P = np.stack([preprocess(W, log=log) for W in W_raws])
    mu, sd = P.mean(0), P.std(0)
    sd = np.where(keep, np.maximum(sd, np.percentile(sd[keep], 10) if keep.any() else 1e-3), 1.0)
    return mu, sd


def deviation(W_raw, mu, sd, keep, log=True):
    """템플릿 대비 개인 구조 편차.

    edge_z: 합의 엣지별 z
    node_dev: 노드에 붙은 합의 엣지의 평균 |z|
    global_dev: 전체 합의 엣지의 평균 |z|
    """
    P = preprocess(W_raw, log=log)
    z = np.where(keep, (P - mu) / sd, 0.0)
    deg = keep.sum(1)
    node = np.where(deg > 0, np.abs(z).sum(1) / np.maximum(deg, 1), 0.0)
    iu = np.triu_indices_from(z, 1)
    k = keep[iu]
    return z, node, float(np.abs(z[iu][k]).mean()) if k.any() else 0.0


def robust_outliers(values: dict, z_thr=3.0) -> dict:
    """지표별로 중앙값과 MAD 기준 이상치를 표시한다."""
    out = {}
    for k, v in values.items():
        v = np.asarray(v, float)
        med = np.nanmedian(v)
        mad = np.nanmedian(np.abs(v - med)) * 1.4826 + 1e-12
        out[k] = np.abs(v - med) / mad > z_thr
    return out

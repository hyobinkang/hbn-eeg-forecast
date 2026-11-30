"""커넥톰 불러오기, 검증, 전처리, QC 지표."""
from __future__ import annotations

import os

import numpy as np

from .atlas import DK68_LABELS


def load_matrix(path: str) -> np.ndarray:
    if path.endswith(".npy"):
        return np.load(path).astype(float)
    delim = "," if path.endswith(".csv") else None
    return np.loadtxt(path, delimiter=delim).astype(float)


def load_subject_matrices(conn_dir: str) -> dict:
    """tck2connectome 출력(weight, length, fa, count)을 읽는다."""
    out = {}
    for key in ("weight", "length", "fa", "count"):
        for ext in (".csv", ".npy", ".txt"):
            p = os.path.join(conn_dir, key + ext)
            if os.path.exists(p):
                out[key] = load_matrix(p)
                break
    if "weight" not in out or "length" not in out:
        raise FileNotFoundError(f"{conn_dir}: weight/length 행렬이 필요합니다 (있는 것: {list(out)})")
    return out


def validate(mats: dict, labels=DK68_LABELS, length_max_mm=250.0) -> list[str]:
    """문제 목록을 반환한다. 비어 있으면 통과다."""
    errs = []
    n = len(labels)
    for k, M in mats.items():
        if M.shape != (n, n):
            errs.append(f"{k}: 크기 {M.shape} ≠ ({n},{n}) - 노드 순서/아틀라스 확인")
            continue
        if not np.all(np.isfinite(M)):
            errs.append(f"{k}: NaN/Inf {int(np.sum(~np.isfinite(M)))}개")
        if np.any(M < 0):
            errs.append(f"{k}: 음수 값")
        asym = np.abs(M - M.T).max() / (np.abs(M).max() + 1e-12)
        if asym > 1e-3:
            errs.append(f"{k}: 비대칭 (상대 {asym:.3g}) - tck2connectome -symmetric 사용 여부")
    if not errs:
        W, L = mats["weight"], mats["length"]
        on = W > 0
        if np.any(L[on] <= 0):
            errs.append("length: 연결된 엣지인데 길이 0")
        if np.nanmax(L) > length_max_mm:
            errs.append(f"length: 최대 {np.nanmax(L):.0f} > {length_max_mm} mm - 단위(mm) 확인")
        if np.nanmax(L) < 1.0 and np.nanmax(L) > 0:
            errs.append("length: 최대값 < 1 - m 단위로 저장된 것 같음 (mm 필요)")
    return errs


def preprocess(W: np.ndarray, log=True, density=None) -> np.ndarray:
    """대칭화, 대각 0, log1p, density, p99 스케일 순으로 처리한다."""
    W = 0.5 * (W + W.T)
    W = np.clip(W, 0, None)
    np.fill_diagonal(W, 0)
    if log:
        W = np.log1p(W)
    if density is not None:
        iu = np.triu_indices_from(W, 1)
        k = int(round(density * len(iu[0])))
        if 0 < k < len(iu[0]):
            thr = np.sort(W[iu])[::-1][k - 1]
            W = np.where(W >= thr, W, 0.0)
    nz = W[W > 0]
    return W / np.percentile(nz, 99) if nz.size else W


def spectral_normalize(W: np.ndarray) -> np.ndarray:
    lam = np.max(np.abs(np.linalg.eigvalsh(0.5 * (W + W.T))))
    return W / max(lam, 1e-12)


def euclid(centroids_mm: np.ndarray) -> np.ndarray:
    return np.linalg.norm(centroids_mm[:, None] - centroids_mm[None], axis=-1)


def qc_metrics(mats: dict, centroids_mm: np.ndarray | None, labels=DK68_LABELS) -> dict:
    W, L = mats["weight"], mats["length"]
    n = W.shape[0]
    iu = np.triu_indices(n, 1)
    on = W[iu] > 0
    deg = (W > 0).sum(1)
    lh = np.array([lab.endswith("-lh") for lab in labels])
    inter = np.outer(lh, ~lh) | np.outer(~lh, lh)
    m = {"density": float(on.mean()), "total_weight": float(W[iu].sum()),
         "n_isolated": int(np.sum(deg == 0)), "min_degree": int(deg.min()),
         "mean_length_mm": float(L[iu][on].mean()) if on.any() else np.nan,
         "interhemi_weight_frac": float(W[inter].sum() / max(W.sum(), 1e-12))}
    if "count" in mats:
        m["n_streamlines_in_matrix"] = float(np.triu(mats["count"], 1).sum())
    if "fa" in mats:
        m["mean_edge_fa"] = float(mats["fa"][iu][on].mean()) if on.any() else np.nan
    if centroids_mm is not None and on.sum() > 3:
        D = euclid(centroids_mm)
        m["len_dist_r"] = float(np.corrcoef(L[iu][on], D[iu][on])[0, 1])   # 섬유 길이는 직선거리와 상관이 높아야 한다
        m["len_over_dist_median"] = float(np.median(L[iu][on] / np.maximum(D[iu][on], 1e-6)))
    return m


def qc_flags(m: dict, cfg) -> list[str]:
    f = []
    if m["density"] < cfg.qc_min_density:
        f.append(f"density {m['density']:.2f} < {cfg.qc_min_density}")
    if m["n_isolated"] > cfg.qc_max_isolated:
        f.append(f"고립 노드 {m['n_isolated']}개")
    if "len_dist_r" in m and m["len_dist_r"] < cfg.qc_min_len_dist_r:
        f.append(f"길이-거리 상관 {m['len_dist_r']:.2f} - 정합(T1-dwi) 또는 라벨 순서 의심")
    if "len_over_dist_median" in m and not (1.0 <= m["len_over_dist_median"] <= 2.5):
        f.append(f"길이/거리 중앙값 {m['len_over_dist_median']:.2f} (정상 약 1.1-1.6)")
    return f

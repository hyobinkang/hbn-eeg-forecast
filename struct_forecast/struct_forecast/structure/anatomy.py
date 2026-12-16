# 영역 중심과 부피 계산

from __future__ import annotations

import numpy as np

from .atlas import DK68_LABELS


# 라벨 볼륨에서 영역 중심, 부피 계산
def centroids_from_labels(data: np.ndarray, affine: np.ndarray, n_nodes: int = 68):
    data = np.asarray(data).astype(int)
    vox_vol = abs(np.linalg.det(affine[:3, :3]))
    C = np.full((n_nodes, 3), np.nan)
    vol = np.zeros(n_nodes)
    missing = []
    for k in range(1, n_nodes + 1):
        ijk = np.argwhere(data == k)
        if len(ijk) == 0:
            missing.append(k)
            continue
        xyz = ijk @ affine[:3, :3].T + affine[:3, 3]
        C[k - 1] = xyz.mean(0)
        vol[k - 1] = len(ijk) * vox_vol
    return C, vol, missing


# nii 노드 영상에서 영역 중심 계산
def centroids_from_nifti(path: str, n_nodes: int = 68):
    import nibabel as nib
    img = nib.load(path)
    return centroids_from_labels(np.asanyarray(img.dataobj), img.affine, n_nodes)


# 좌우 반구 뒤바뀜 확인
def check_hemispheres(C: np.ndarray, labels=DK68_LABELS, tol_mm: float = 3.0, max_bad: int = 4) -> list[str]:
    lh = np.array([lab.endswith("-lh") for lab in labels])
    ok = ~np.isnan(C[:, 0])
    mx_l, mx_r = np.nanmean(C[lh & ok, 0]), np.nanmean(C[~lh & ok, 0])
    if mx_l > mx_r:
        return ["좌우 반구가 뒤바뀌었다 (왼쪽 평균 x > 오른쪽 평균 x)"]
    mid = 0.5 * (mx_l + mx_r)
    bad = int(np.sum(C[lh & ok, 0] > mid + tol_mm) + np.sum(C[~lh & ok, 0] < mid - tol_mm))
    return [f"반구 기준선 반대편 영역 {bad}개"] if bad > max_bad else []

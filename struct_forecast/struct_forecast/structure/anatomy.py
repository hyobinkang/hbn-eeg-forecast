"""노드 라벨 영상에서 영역 중심과 부피를 구한다."""
from __future__ import annotations

import numpy as np

from .atlas import DK68_LABELS


def centroids_from_labels(data: np.ndarray, affine: np.ndarray, n_nodes: int = 68):
    """정수 라벨 볼륨에서 영역 중심(mm), 부피(mm3), 빠진 노드를 구한다.

    값 1..n_nodes가 노드 순서다. affine은 voxel 좌표를 scanner RAS mm로 바꾼다.
    """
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


def centroids_from_nifti(path: str, n_nodes: int = 68):
    """nii 노드 영상에서 중심을 구한다. nibabel이 필요하다."""
    import nibabel as nib
    img = nib.load(path)
    return centroids_from_labels(np.asanyarray(img.dataobj), img.affine, n_nodes)


def check_hemispheres(C: np.ndarray, labels=DK68_LABELS) -> list[str]:
    """좌우 짝 영역을 비교한다. lh 영역이 rh 짝보다 왼쪽(x가 작음)에 있어야 한다.

    스캐너 좌표는 원점이 정중선에 있지 않으므로 x 부호 대신 짝끼리 비교한다.
    """
    idx = {lab: i for i, lab in enumerate(labels)}
    bad = n = 0
    for lab, i in idx.items():
        if not lab.endswith("-lh"):
            continue
        j = idx.get(lab[:-3] + "-rh")
        if j is None or np.isnan(C[i, 0]) or np.isnan(C[j, 0]):
            continue
        n += 1
        bad += C[i, 0] >= C[j, 0]
    return [f"반구 좌표 불일치 {bad}/{n}쌍: 좌우 뒤집힘이나 라벨 순서를 확인한다"] if bad > 2 else []

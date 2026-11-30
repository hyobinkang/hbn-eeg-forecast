"""DK68 노드 순서와 FreeSurfer 라벨 번호.

왼쪽 34개 다음 오른쪽 34개다. 반구 안은 FreeSurferColorLUT 번호 순이다.
행렬, 리드필드, 좌표가 모두 이 순서를 따른다.
"""
from __future__ import annotations

DK34 = [  # FreeSurferColorLUT 1001-1035, 1004 corpuscallosum 제외
    (1, "bankssts"), (2, "caudalanteriorcingulate"), (3, "caudalmiddlefrontal"), (5, "cuneus"),
    (6, "entorhinal"), (7, "fusiform"), (8, "inferiorparietal"), (9, "inferiortemporal"),
    (10, "isthmuscingulate"), (11, "lateraloccipital"), (12, "lateralorbitofrontal"), (13, "lingual"),
    (14, "medialorbitofrontal"), (15, "middletemporal"), (16, "parahippocampal"), (17, "paracentral"),
    (18, "parsopercularis"), (19, "parsorbitalis"), (20, "parstriangularis"), (21, "pericalcarine"),
    (22, "postcentral"), (23, "posteriorcingulate"), (24, "precentral"), (25, "precuneus"),
    (26, "rostralanteriorcingulate"), (27, "rostralmiddlefrontal"), (28, "superiorfrontal"),
    (29, "superiorparietal"), (30, "superiortemporal"), (31, "supramarginal"), (32, "frontalpole"),
    (33, "temporalpole"), (34, "transversetemporal"), (35, "insula"),
]


def dk68_nodes():
    """(노드 번호, FreeSurfer 번호, 'ctx-lh-name', 'name-lh') 목록."""
    out = []
    for h, base in (("lh", 1000), ("rh", 2000)):
        for off, name in DK34:
            out.append((len(out) + 1, base + off, f"ctx-{h}-{name}", f"{name}-{h}"))
    return out


DK68_LABELS = [n[3] for n in dk68_nodes()]          # 'bankssts-lh' 형식
DK68_FS_IDS = [n[1] for n in dk68_nodes()]          # 1001, ... 2035


def write_mrtrix_lut(path: str) -> str:
    """MRtrix labelconvert용 LUT를 쓴다. 형식은 fs_default.txt와 같다.

    변환 후 nodes.mif 값 1..68이 노드 순서가 된다.
    """
    with open(path, "w") as fh:
        for idx, _, fsname, short in dk68_nodes():
            r, g, b = (37 * idx) % 256, (83 * idx) % 256, (151 * idx) % 256
            fh.write(f"{idx}\t{short}\t{fsname}\t{r}\t{g}\t{b}\t255\n")
    return path


def hemisphere(label: str) -> str:
    return label.rsplit("-", 1)[-1]


OCCIPITAL = ["pericalcarine", "cuneus", "lingual", "lateraloccipital"]   # 시각 자극 정답 영역


def region_index(labels, names, hemi=None):
    """labels에서 DK 이름과 반구에 맞는 노드 번호를 찾는다."""
    import numpy as np
    return np.array([i for i, lab in enumerate(labels) if lab.rsplit("-", 1)[0] in names
                     and (hemi is None or lab.endswith("-" + hemi))], int)

# DK68 노드 순서와 LUT

from __future__ import annotations

DK34 = [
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


# DK68 노드 목록
def dk68_nodes():
    out = []
    for h, base in (("lh", 1000), ("rh", 2000)):
        for off, name in DK34:
            out.append((len(out) + 1, base + off, f"ctx-{h}-{name}", f"{name}-{h}"))
    return out


DK68_LABELS = [n[3] for n in dk68_nodes()]
DK68_FS_IDS = [n[1] for n in dk68_nodes()]


# MRtrix LUT 저장
def write_mrtrix_lut(path: str) -> str:
    with open(path, "w") as fh:
        for idx, _, fsname, short in dk68_nodes():
            r, g, b = (37 * idx) % 256, (83 * idx) % 256, (151 * idx) % 256
            fh.write(f"{idx}\t{short}\t{fsname}\t{r}\t{g}\t{b}\t255\n")
    return path


# 노드 반구 판별
def hemisphere(label: str) -> str:
    return label.rsplit("-", 1)[-1]


OCCIPITAL = ["pericalcarine", "cuneus", "lingual", "lateraloccipital"]


# 영역 이름으로 노드 번호 찾기
def region_index(labels, names, hemi=None):
    import numpy as np
    return np.array([i for i, lab in enumerate(labels) if lab.rsplit("-", 1)[0] in names
                     and (hemi is None or lab.endswith("-" + hemi))], int)

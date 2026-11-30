"""StructuralPrior: 구조 모듈 출력이자 EEG 쪽과의 인터페이스.

피험자당 .npz 하나다.

    subject, labels           노드 순서는 atlas.DK68_LABELS
    centroids_mm              영역 중심
    W_raw, W                  SIFT2 가중치 원본, 전처리 후 스펙트럼 반경 1
    L_mm, FA                  엣지 평균 섬유 길이, FA (0이면 연결 없음)
    W_template, L_template_mm train 합의 템플릿
    edge_z, node_dev, global_dev  템플릿 대비 편차
    K, ch_names               영역 리드필드 (선택)
    qc, provenance

EEG 모델은 view(condition)이 주는 StructureView만 쓴다.
condition은 own, template, shuffled, none 중 하나이고 모델은 조건 이름을 모른다.
"""
from __future__ import annotations

import json
import zlib
from dataclasses import dataclass, field

import numpy as np

from .connectome import spectral_normalize

SCHEMA = "nw-struct-1.0"
CONDITIONS = ("own", "template", "shuffled", "none")


@dataclass
class StructureView:
    """조건별 구조. EEG 모델에 넘긴다."""
    W: np.ndarray                 # (R,R) 스펙트럼 정규화 가중치. none 조건이면 0
    L_m: np.ndarray               # (R,R) 섬유 길이 [m]
    centroids_mm: np.ndarray      # (R,3)
    labels: list
    K: np.ndarray | None = None   # (M,R) 리드필드
    ch_names: list | None = None

    def adjacency(self, kind: str = "sym", self_loops: bool = True) -> np.ndarray:
        """정규화 인접행렬. sym은 D^-1/2 (W+I) D^-1/2, rw는 D^-1 (W+I)다."""
        A = self.W + (np.eye(len(self.W)) if self_loops else 0)
        d = A.sum(1)
        d = np.where(d > 0, d, 1.0)
        if kind == "sym":
            s = 1 / np.sqrt(d)
            return s[:, None] * A * s[None]
        if kind == "rw":
            return A / d[:, None]
        raise ValueError(kind)

    def delays(self, v_m_per_s: float) -> np.ndarray:
        """전도 지연 L / v (s). 연결 없는 쌍은 0이다."""
        return np.where(self.W > 0, self.L_m / v_m_per_s, 0.0)

    def laplacian_eigenmodes(self, k: int = 10):
        """정규화 라플라시안 고유모드. (고유값, 고유벡터)를 반환한다."""
        A = self.adjacency("sym", self_loops=False)
        Lap = np.eye(len(A)) - A
        w, V = np.linalg.eigh(Lap)
        return w[:k], V[:, :k]


@dataclass
class StructuralPrior:
    subject: str
    labels: list
    centroids_mm: np.ndarray
    W_raw: np.ndarray
    L_mm: np.ndarray
    FA: np.ndarray | None = None
    W_template: np.ndarray | None = None
    L_template_mm: np.ndarray | None = None
    edge_z: np.ndarray | None = None
    node_dev: np.ndarray | None = None
    global_dev: float | None = None
    K: np.ndarray | None = None
    ch_names: list | None = None
    qc: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)
    W: np.ndarray | None = None          # 전처리된 가중치. build 단계에서 채운다

    @property
    def D_mm(self):
        return np.linalg.norm(self.centroids_mm[:, None] - self.centroids_mm[None], axis=-1)

    def view(self, condition: str = "own", seed: int = 0) -> StructureView:
        if condition not in CONDITIONS:
            raise ValueError(f"condition은 {CONDITIONS} 중 하나")
        W, L = self.W, self.L_mm
        if condition == "template":
            if self.W_template is None:
                raise ValueError("템플릿이 없습니다: cohort 단계(build_cohort.py template)를 먼저 실행")
            W, L = self.W_template, self.L_template_mm
        elif condition == "shuffled":
            # 가중치 분포는 유지하고 해부학적 대응만 섞는다. W와 L에 같은 순열을 쓴다
            p = np.random.default_rng(seed + zlib.crc32(self.subject.encode()) % 100000).permutation(len(W))
            W, L = W[np.ix_(p, p)], L[np.ix_(p, p)]
        elif condition == "none":
            W = np.zeros_like(W)
        return StructureView(W=W.copy(), L_m=L / 1000.0, centroids_mm=self.centroids_mm.copy(),
                             labels=list(self.labels), K=None if self.K is None else self.K.copy(),
                             ch_names=self.ch_names)

    def save(self, path: str):
        arr = {"schema": SCHEMA, "subject": self.subject, "labels": np.array(self.labels),
               "centroids_mm": self.centroids_mm, "W_raw": self.W_raw, "W": self.W, "L_mm": self.L_mm,
               "qc": json.dumps(self.qc, default=float), "provenance": json.dumps(self.provenance)}
        for k in ("FA", "W_template", "L_template_mm", "edge_z", "node_dev", "K"):
            if getattr(self, k) is not None:
                arr[k] = getattr(self, k)
        if self.global_dev is not None:
            arr["global_dev"] = self.global_dev
        if self.ch_names is not None:
            arr["ch_names"] = np.array(self.ch_names)
        np.savez_compressed(path, **arr)

    @staticmethod
    def load(path: str) -> "StructuralPrior":
        d = np.load(path, allow_pickle=False)
        if str(d["schema"]) != SCHEMA:
            raise ValueError(f"스키마 {d['schema']} ≠ {SCHEMA}")
        g = lambda k: d[k] if k in d.files else None
        return StructuralPrior(
            subject=str(d["subject"]), labels=[str(x) for x in d["labels"]], centroids_mm=d["centroids_mm"],
            W_raw=d["W_raw"], W=d["W"], L_mm=d["L_mm"], FA=g("FA"), W_template=g("W_template"),
            L_template_mm=g("L_template_mm"), edge_z=g("edge_z"), node_dev=g("node_dev"),
            global_dev=float(d["global_dev"]) if "global_dev" in d.files else None, K=g("K"),
            ch_names=[str(x) for x in d["ch_names"]] if "ch_names" in d.files else None,
            qc=json.loads(str(d["qc"])), provenance=json.loads(str(d["provenance"])))


def finalize_weights(W_raw, log=True, density=None):
    from .connectome import preprocess
    return spectral_normalize(preprocess(W_raw, log=log, density=density))

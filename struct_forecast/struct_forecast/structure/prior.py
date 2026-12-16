# 구조 prior 저장 형식과 조건별 뷰

from __future__ import annotations

import json
import zlib
from dataclasses import dataclass, field

import numpy as np

from .connectome import spectral_normalize

SCHEMA = "nw-struct-1.0"
CONDITIONS = ("own", "template", "shuffled", "none")


# 조건별 구조
@dataclass
class StructureView:
    W: np.ndarray
    L_m: np.ndarray
    centroids_mm: np.ndarray
    labels: list
    K: np.ndarray | None = None
    ch_names: list | None = None

    # 정규화 인접행렬 계산
    def adjacency(self, kind: str = "sym", self_loops: bool = True) -> np.ndarray:
        A = self.W + (np.eye(len(self.W)) if self_loops else 0)
        d = A.sum(1)
        d = np.where(d > 0, d, 1.0)
        if kind == "sym":
            s = 1 / np.sqrt(d)
            return s[:, None] * A * s[None]
        if kind == "rw":
            return A / d[:, None]
        raise ValueError(kind)

    # 전도 지연 계산
    def delays(self, v_m_per_s: float) -> np.ndarray:
        return np.where(self.W > 0, self.L_m / v_m_per_s, 0.0)

    # 라플라시안 고유모드 계산
    def laplacian_eigenmodes(self, k: int = 10):
        A = self.adjacency("sym", self_loops=False)
        Lap = np.eye(len(A)) - A
        w, V = np.linalg.eigh(Lap)
        return w[:k], V[:, :k]


# 대상자 구조 prior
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
    W: np.ndarray | None = None

    # 영역 중심 거리 행렬
    @property
    def D_mm(self):
        return np.linalg.norm(self.centroids_mm[:, None] - self.centroids_mm[None], axis=-1)

    # own/template/shuffled/none 뷰 생성
    def view(self, condition: str = "own", seed: int = 0) -> StructureView:
        if condition not in CONDITIONS:
            raise ValueError(f"condition은 {CONDITIONS} 중 하나")
        W, L = self.W, self.L_mm
        if condition == "template":
            if self.W_template is None:
                raise ValueError("템플릿이 없습니다: cohort 단계(build_cohort.py template)를 먼저 실행")
            W, L = self.W_template, self.L_template_mm
        elif condition == "shuffled":
            p = np.random.default_rng(seed + zlib.crc32(self.subject.encode()) % 100000).permutation(len(W))
            W, L = W[np.ix_(p, p)], L[np.ix_(p, p)]
        elif condition == "none":
            W = np.zeros_like(W)
        return StructureView(W=W.copy(), L_m=L / 1000.0, centroids_mm=self.centroids_mm.copy(),
                             labels=list(self.labels), K=None if self.K is None else self.K.copy(),
                             ch_names=self.ch_names)

    # prior 저장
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

    # prior 읽기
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


# 연결 가중치 전처리
def finalize_weights(W_raw, log=True, density=None):
    from .connectome import preprocess
    return spectral_normalize(preprocess(W_raw, log=log, density=density))

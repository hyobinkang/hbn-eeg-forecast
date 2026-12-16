# 구조 제약 ERP와 축소 대조

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..dynamics.propagation import event_templates


# 구조 ERP 설정
@dataclass
class ERPConfig:
    delays_ms: tuple = (20, 40, 60, 80, 100, 120)
    ridge: tuple = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
    f_local: tuple = (0.0, 6.0, 10.0)
    v_grid: tuple = (3.0, 5.0, 7.0, 10.0, 15.0, 20.0)
    tau_local: float = 0.075
    gain: float = 0.86
    pulse_s: float = 0.01


# 진입 영역 x 국소 응답 기저 생성
def build_bank(view, K, v, fs, T, cfg: ERPConfig, no_coupling=False, entry=None):
    entry = np.arange(view.W.shape[0]) if entry is None else np.asarray(entry)
    bank, region = [], []
    for f in cfg.f_local:
        G = event_templates(view.W, view.L_m, K, v, fs, T, cfg.tau_local,
                            0.0 if no_coupling else cfg.gain, cfg.pulse_s, regions=entry, f_local=f)
        bank.append(G)
        region.append(entry)
    bank = np.concatenate(bank).astype(np.float64)
    n = np.linalg.norm(bank.reshape(len(bank), -1), axis=1, keepdims=True)
    return bank / (n[:, :, None] + 1e-12), np.concatenate(region)


# 구조 제약 ERP 투영
class StructERP:
    # 기저 그람 행렬 분해
    def __init__(self, banks: dict, fs, cfg: ERPConfig):
        self.cfg, self.fs = cfg, fs
        v0 = next(iter(banks))
        self.T, self.C = banks[v0][0].shape[1], banks[v0][0].shape[2]
        self.region = banks[v0][1]
        self.delays = sorted({int(round(d / 1000 * fs)) for d in cfg.delays_ms if round(d / 1000 * fs) < self.T})
        self._X, self._eig = {}, {}
        for v, (bank, _) in banks.items():
            for d in self.delays:
                X = np.zeros_like(bank)
                X[:, d:] = bank[:, :self.T - d]
                X = X.reshape(len(bank), -1)
                s, U = np.linalg.eigh(X @ X.T)
                self._X[(v, d)], self._eig[(v, d)] = X, (np.maximum(s, 0), U)

    # 릿지 계수 계산
    def coef(self, E, sel):
        v, d, r = sel
        s, U = self._eig[(v, d)]
        lam = r * float(s.mean())
        XE = self._X[(v, d)] @ E.reshape(len(E), -1).T
        return (U @ ((U.T @ XE) / (s + lam)[:, None])).T

    # 구조 투영 결과 계산
    def hat(self, E, sel):
        v, d, _ = sel
        return (self.coef(E, sel) @ self._X[(v, d)]).reshape(E.shape)

    # 홀짝 분할로 v, 지연, 릿지 선택
    def select(self, Y):
        A, B = Y[0::2].mean(0, keepdims=True), Y[1::2].mean(0, keepdims=True)
        best, arg = np.inf, None
        for (v, d) in self._X:
            for r in self.cfg.ridge:
                sel = (v, d, r)
                e = np.sum((self.hat(A, sel) - B) ** 2) + np.sum((self.hat(B, sel) - A) ** 2)
                if e < best:
                    best, arg = e, sel
        return arg

    # 본인 제외 평균의 구조 투영
    def loo(self, Y, sel):
        N = len(Y)
        hm = self.hat(Y.mean(0, keepdims=True), sel)
        return (N * hm - self.hat(Y, sel)) / (N - 1)

    # 진입 영역별 에너지 비율 계산
    def region_energy(self, E, sel, n_regions):
        b = self.coef(E, sel)[0]
        en = np.bincount(self.region, weights=b ** 2, minlength=n_regions)
        return en / max(en.sum(), 1e-30)


# 구조 없는 축소 대조
class ShrinkERP:
    # 후보 rank, alpha 저장
    def __init__(self, ranks=(1, 2, 3, 5, 8, 0), alphas=(0.25, 0.5, 0.75, 1.0)):
        self.ranks, self.alphas = ranks, alphas

    # SVD 상위 성분 자르기
    @staticmethod
    def _trunc(E, k):
        if k <= 0:
            return E
        U, s, Vt = np.linalg.svd(E, full_matrices=False)
        return (U[:, :k] * s[:k]) @ Vt[:k]

    # 자르기와 크기 축소 적용
    def apply(self, E, sel):
        k, a = sel
        return a * self._trunc(E, k)

    # 홀짝 분할로 rank, alpha 선택
    def select(self, Y):
        A, B = Y[0::2].mean(0), Y[1::2].mean(0)
        best, arg = np.inf, None
        for k in self.ranks:
            tA, tB = self._trunc(A, k), self._trunc(B, k)
            for a in self.alphas:
                e = np.sum((a * tA - B) ** 2) + np.sum((a * tB - A) ** 2)
                if e < best:
                    best, arg = e, (k, a)
        return arg

    # 본인 제외 평균 축소
    def loo(self, Y, sel):
        S, N = Y.sum(0), len(Y)
        return np.stack([self.apply((S - Y[i]) / (N - 1), sel) for i in range(N)])


# 데이터 모델 예측에 사건 성분 결합
def combine(dm, ctx, E, L, P0=None):
    P0 = dm.predict(ctx) if P0 is None else P0
    return P0 + E[:, L:] - dm.delta(E[:, :L].astype(np.float32))

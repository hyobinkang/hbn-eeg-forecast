# 전도속도 적합과 기존 시행별 구조 보정

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..dynamics import sgm
from ..dynamics.propagation import event_templates


# 구조 보정 설정
@dataclass
class CorrectionConfig:
    tau_local: float = 0.075
    gain: float = 0.86
    pulse_s: float = 0.01
    sgm_seconds: float = 120.0
    sgm_fmin: float = 2.0
    sgm_fmax: float = 40.0
    sgm_maxiter: int = 200
    sgm_rank: int = 30
    min_segment_s: float = 2.0


# 구간별 교차스펙트럼 가중 평균
def segment_cross_spectrum(segs, fs, seconds, fmin, fmax, min_seg_s):
    used, acc, w_tot, freqs = 0, None, 0.0, None
    for s in segs:
        if used >= seconds * fs:
            break
        s = np.asarray(s[: int(seconds * fs) - used], dtype=np.float64)
        if len(s) < min_seg_s * fs:
            continue
        f, S, _ = sgm.cross_spectrum(s, fs, fmin=fmin, fmax=fmax)
        acc = S * len(s) if acc is None else acc + S * len(s)
        w_tot += len(s)
        used += len(s)
        freqs = f
    if acc is None:
        raise ValueError("SGM 적합용 휴지기 구간이 없습니다")
    return freqs, acc / w_tot, used / fs


# 기존 방식 구조 보정
class StructuralCorrection:
    # 구조 뷰와 리드필드 저장
    def __init__(self, view, K_z: np.ndarray, cfg: CorrectionConfig, no_coupling: bool = False):
        self.view, self.K, self.cfg, self.no_coupling = view, K_z, cfg, no_coupling

    # 눈감음 휴지기로 SGM 적합
    def fit_dynamics(self, closed_segs, fs):
        c = self.cfg
        f, S, sec = segment_cross_spectrum(closed_segs, fs, c.sgm_seconds, c.sgm_fmin, c.sgm_fmax, c.min_segment_s)
        self.params, _ = sgm.fit_sgm(f, S, self.view.W, self.view.L_m, self.K,
                                     fix_no_coupling=self.no_coupling, maxiter=c.sgm_maxiter, rank=c.sgm_rank)
        self.v = 6.0 if self.no_coupling else self.params.v
        self.freqs, self.fit_seconds = f, sec
        self._P = sgm.subspace(S, min(c.sgm_rank or S.shape[1], S.shape[1]))
        self.psd_data = np.real(np.einsum("fii->fi", sgm.project(S, self._P)))
        self.psd_ratio = float(np.median(self.psd_model() / np.maximum(self.psd_data, 1e-30)))
        return self

    # 동역학 적합과 템플릿 생성
    def fit(self, closed_segs, fs, L, H):
        c = self.cfg
        self.fit_dynamics(closed_segs, fs)
        v = self.v
        self.G = event_templates(self.view.W, self.view.L_m, self.K, v, fs, L + H, c.tau_local,
                                 0.0 if self.no_coupling else c.gain, c.pulse_s)
        self.L, self.H = L, H
        Go = self.G[:, :L].reshape(len(self.G), -1)
        self._Go, self._gg = Go, np.einsum("ri,ri->r", Go, Go) + 1e-12
        return self

    # 모델 PSD 계산
    def psd_model(self):
        Sm = sgm.sensor_spectrum(self.freqs, self.view.W, self.view.L_m, self._P.T @ self.K, self.params)
        return np.real(np.einsum("fii->fi", Sm))

    # 잔차로 시작 영역 추정
    def localize(self, resid):
        r = resid.reshape(len(resid), -1).astype(np.float64)
        rg = r @ self._Go.T
        a = rg / self._gg
        err = np.einsum("bi,bi->b", r, r)[:, None] - 2 * a * rg + a ** 2 * self._gg
        k = np.argmin(err, 1)
        return k, a[np.arange(len(k)), k], np.argsort(np.argsort(err, 1), 1)

    # 사건 성분 계산
    def event_part(self, k, a):
        return a[:, None, None] * self.G[k]

    # 데이터 모델 예측에 사건 성분 결합
    def combine(self, data_model, ctx, k, a):
        e = self.event_part(k, a)
        return data_model.predict(ctx) + e[:, self.L:] - data_model.delta(e[:, :self.L].astype(np.float32))

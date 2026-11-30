"""팀 데이터 모델 예측에 dwi 구조 전파 성분을 더한다.

리드필드는 K_z = K / ch_std로 팀 z-score 스케일에 맞춘다.
v는 눈감음 휴지기 교차스펙트럼으로 적합한다.
시작 영역 k와 진폭 a는 첫 40 ms 잔차(ctx - AR 배경)에 최소제곱으로 맞춘다.

    pred = D(ctx) + a * G_k[L:] - (D(a * G_k[:L]) - D(0))

D가 AR이면 정확한 분해이고 신경망이면 근사다.
기존 하이브리드는 AR(자극 전 이력)[L:] + a * G_k[L:]이다.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..dynamics import sgm
from ..dynamics.propagation import event_templates


@dataclass
class CorrectionConfig:
    tau_local: float = 0.075
    gain: float = 0.86
    pulse_s: float = 0.01
    sgm_seconds: float = 120.0
    sgm_fmin: float = 2.0
    sgm_fmax: float = 40.0
    sgm_maxiter: int = 200
    min_segment_s: float = 2.0


def segment_cross_spectrum(segs, fs, seconds, fmin, fmax, min_seg_s):
    """구간별 Welch 교차스펙트럼을 길이 가중 평균한다. 구간 경계를 넘는 창은 없다."""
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


class StructuralCorrection:
    def __init__(self, view, K_z: np.ndarray, cfg: CorrectionConfig, no_coupling: bool = False):
        """view는 조건별 구조다. K_z는 팀 채널 순서와 스케일에 맞춘 리드필드다."""
        self.view, self.K, self.cfg, self.no_coupling = view, K_z, cfg, no_coupling

    def fit(self, closed_segs, fs, L, H):
        c = self.cfg
        f, S, sec = segment_cross_spectrum(closed_segs, fs, c.sgm_seconds, c.sgm_fmin, c.sgm_fmax, c.min_segment_s)
        self.params, _ = sgm.fit_sgm(f, S, self.view.W, self.view.L_m, self.K,
                                     fix_no_coupling=self.no_coupling, maxiter=c.sgm_maxiter)
        self.freqs, self.psd_data = f, np.real(np.einsum("fcc->fc", S))          # 시각화용 (채널별 PSD)
        v = 6.0 if self.no_coupling else self.params.v
        self.G = event_templates(self.view.W, self.view.L_m, self.K, v, fs, L + H, c.tau_local,
                                 0.0 if self.no_coupling else c.gain, c.pulse_s)       # (68, L+H, C)
        self.L, self.H, self.fit_seconds = L, H, sec
        Go = self.G[:, :L].reshape(len(self.G), -1)
        self._Go, self._gg = Go, np.einsum("ri,ri->r", Go, Go) + 1e-12
        return self

    def psd_model(self):
        """적합 모델의 채널별 PSD. 시각화용이다."""
        Sm = sgm.sensor_spectrum(self.freqs, self.view.W, self.view.L_m, self.K, self.params)
        return np.real(np.einsum("fcc->fc", Sm))

    def localize(self, resid):
        """잔차로 시작 영역, 진폭, 영역별 순위를 구한다. 순위 0이 가장 잘 맞는다."""
        r = resid.reshape(len(resid), -1).astype(np.float64)
        rg = r @ self._Go.T
        a = rg / self._gg
        err = np.einsum("bi,bi->b", r, r)[:, None] - 2 * a * rg + a ** 2 * self._gg
        k = np.argmin(err, 1)
        return k, a[np.arange(len(k)), k], np.argsort(np.argsort(err, 1), 1)

    def event_part(self, k, a):
        """a * G_k 전체 구간. shape은 (n, L+H, C)이다."""
        return a[:, None, None] * self.G[k]

    def combine(self, data_model, ctx, k, a):
        e = self.event_part(k, a)
        return data_model.predict(ctx) + e[:, self.L:] - data_model.delta(e[:, :self.L].astype(np.float32))

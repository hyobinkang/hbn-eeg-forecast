"""휴지기 EEG 교차스펙트럼으로 전역 동역학 파라미터를 적합한다.

여기서 구한 v로 전파 지연 tau = L / v를 정한다.

    h(f) = 1 / (1 - a1 z^-1 - a2 z^-2)
    C(f) = W * exp(-j 2 pi f tau)
    H(f) = (I - g diag(h) C(f))^-1 diag(h),  g = loop_gain / max|h|
    S_x  = sigma_p^2 H H^H + beta f^-chi I
    S_y  = K S_x K^T + sigma_n^2 I

손실은 Whittle NLL이다.
파라미터는 f0, bw, loop_gain, v, sigma_p, beta, chi, sigma_n 8개다.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy.optimize import minimize

FS_SIM = 500.0      # 공진자와 지연을 정의하는 내부 샘플링


# 파라미터
@dataclass
class SGMParams:
    f0: float = 10.0          # 공진 주파수 [Hz]
    bw: float = 2.0           # 공진 대역폭 [Hz]
    loop_gain: float = 0.5    # 전역 결합 루프 이득 (0 = 결합 없음)
    v: float = 6.0            # 전도속도 [m/s]
    sigma_p: float = 1.0      # 영역 구동 잡음
    beta: float = 1.0         # 1/f 성분 크기
    chi: float = 1.0          # 1/f 지수
    sigma_n: float = 0.1      # 센서 잡음

    def to_vec(self) -> np.ndarray:
        s = lambda p: np.log(p / (1 - p))
        return np.array([s((self.f0 - 6) / 8), np.log(self.bw), s(self.loop_gain / 0.95),
                         np.log(self.v), np.log(self.sigma_p), np.log(self.beta),
                         self.chi, np.log(self.sigma_n)])

    @staticmethod
    def from_vec(x: np.ndarray) -> "SGMParams":
        x = np.clip(np.asarray(x, float), -30, 30)       # 탐색 중 exp 넘침 방지
        sg = lambda u: 1 / (1 + np.exp(-u))
        return SGMParams(f0=6 + 8 * sg(x[0]), bw=float(np.exp(x[1])),
                         loop_gain=0.95 * sg(x[2]), v=float(np.exp(x[3])),
                         sigma_p=float(np.exp(x[4])), beta=float(np.exp(x[5])),
                         chi=float(x[6]), sigma_n=float(np.exp(x[7])))

    def as_dict(self):
        return {k: float(v) for k, v in asdict(self).items()}


def ar2_coeffs(f0, bw, fs=FS_SIM):
    """공진 주파수와 대역폭을 AR(2) 계수로 바꾼다."""
    r = np.exp(-np.pi * np.asarray(bw) / fs)
    th = 2 * np.pi * np.asarray(f0) / fs
    return 2 * r * np.cos(th), -r ** 2


def local_response(freqs, f0, bw, fs=FS_SIM):
    a1, a2 = ar2_coeffs(f0, bw, fs)
    z1 = np.exp(-2j * np.pi * np.asarray(freqs) / fs)
    return 1.0 / (1 - a1 * z1 - a2 * z1 ** 2)


def peak_gain(f0, bw, fs=FS_SIM):
    grid = np.linspace(0.5, 60, 600)
    return float(np.max(np.abs(local_response(grid, f0, bw, fs))))


def coupling_g(p: SGMParams) -> float:
    return p.loop_gain / peak_gain(p.f0, p.bw)


# 전달함수와 스펙트럼
def transfer(freqs: np.ndarray, W: np.ndarray, L: np.ndarray, p: SGMParams) -> np.ndarray:
    """전달함수 H(f). shape은 (F, R, R)이다."""
    R = W.shape[0]
    h = local_response(freqs, p.f0, p.bw)                          # (F,)
    g = coupling_g(p)
    tau = L / p.v
    C = W[None] * np.exp(-2j * np.pi * freqs[:, None, None] * tau[None])   # (F,R,R)
    A = np.eye(R)[None] - g * h[:, None, None] * C
    return np.linalg.solve(A, np.broadcast_to(np.eye(R), A.shape)) * h[:, None, None]


def sensor_spectrum(freqs, W, L, K, p: SGMParams) -> np.ndarray:
    """센서 교차스펙트럼 S_y(f). shape은 (F, M, M)이다."""
    H = transfer(freqs, W, L, p)
    KH = K[None] @ H                                               # (F,M,R)
    Sy = p.sigma_p ** 2 * KH @ np.conj(np.swapaxes(KH, 1, 2))
    pink = p.beta * np.maximum(freqs, 0.5) ** (-p.chi)
    Sy = Sy + pink[:, None, None] * (K @ K.T)[None]
    M = K.shape[0]
    return Sy + (p.sigma_n ** 2) * np.eye(M)[None]


# Welch 교차스펙트럼
def cross_spectrum(y: np.ndarray, fs: float, nperseg: int | None = None,
                   fmin: float = 2.0, fmax: float = 40.0):
    """Welch 교차스펙트럼. freqs, S, 유효 세그먼트 수를 반환한다."""
    nperseg = nperseg or int(fs)
    step = nperseg // 2
    win = np.hanning(nperseg)
    scale = 1.0 / (fs * (win ** 2).sum())
    segs = [y[i:i + nperseg] for i in range(0, y.shape[0] - nperseg + 1, step)]
    X = np.fft.rfft(np.stack(segs) * win[None, :, None], axis=1)  # (S,Fall,M)
    f_all = np.fft.rfftfreq(nperseg, 1 / fs)
    sel = (f_all >= fmin) & (f_all <= fmax)
    X = X[:, sel]
    S = 2 * scale * np.einsum("sfm,sfn->fmn", X, np.conj(X)) / X.shape[0]
    n_eff = max(1.0, len(segs) / 1.9)   # 50% 겹침 Hann 창 기준 독립 세그먼트 수 근사
    return f_all[sel], S, n_eff


def whittle_nll(S_model: np.ndarray, S_data: np.ndarray) -> float:
    """주파수 평균 Whittle NLL. 상수항은 뺐다."""
    sign, logdet = np.linalg.slogdet(S_model)
    tr = np.real(np.trace(np.linalg.solve(S_model, S_data), axis1=1, axis2=2))
    return float(np.mean(logdet.real + tr))


# 적합
def init_params(freqs, S_data, K) -> SGMParams:
    psd = np.real(np.einsum("fmm->f", S_data)) / S_data.shape[1]
    band = (freqs >= 6) & (freqs <= 14)
    f0 = float(freqs[band][np.argmax(psd[band])]) if band.any() else 10.0
    lvl = float(np.median(psd))
    return SGMParams(f0=np.clip(f0, 6.5, 13.5), bw=2.0, loop_gain=0.4, v=6.0,
                     sigma_p=np.sqrt(lvl) * 0.05, beta=lvl * 0.5, chi=1.0,
                     sigma_n=np.sqrt(lvl) * 0.3)


def fit_sgm(freqs, S_data, W, L, K, init: SGMParams | None = None,
            fix_no_coupling: bool = False, maxiter: int = 200) -> tuple[SGMParams, float]:
    """Whittle NLL을 최소화해 파라미터 8개를 추정한다."""
    p0 = init or init_params(freqs, S_data, K)
    x0 = p0.to_vec()
    if fix_no_coupling:
        free = np.array([0, 1, 4, 5, 6, 7])
    else:
        free = np.arange(8)

    def unpack(z):
        x = x0.copy()
        x[free] = z
        p = SGMParams.from_vec(x)
        if fix_no_coupling:
            p.loop_gain = 0.0
        return p

    def obj(z):
        try:
            val = whittle_nll(sensor_spectrum(freqs, W, L, K, unpack(z)), S_data)
        except np.linalg.LinAlgError:
            return 1e10
        return val if np.isfinite(val) else 1e10

    best = None
    starts = [x0[free]]
    if not fix_no_coupling:      # 결합 이득과 속도는 국소해가 있어 시작점을 2개 쓴다
        alt = x0.copy()
        alt[2], alt[3] = 0.8, np.log(9.0)
        starts.append(alt[free])
    for z0 in starts:
        res = minimize(obj, z0, method="L-BFGS-B", options={"maxiter": maxiter})
        if best is None or res.fun < best.fun:
            best = res
    return unpack(best.x), float(best.fun)


def evaluate_nll(freqs, S_data, W, L, K, p: SGMParams) -> float:
    return whittle_nll(sensor_spectrum(freqs, W, L, K, p), S_data)

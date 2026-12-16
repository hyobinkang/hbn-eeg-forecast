# 휴지기 교차스펙트럼으로 스펙트럼 그래프 모델 적합

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy.optimize import minimize

FS_SIM = 500.0


# SGM 파라미터 묶음
@dataclass
class SGMParams:
    f0: float = 10.0
    bw: float = 2.0
    loop_gain: float = 0.5
    v: float = 6.0
    sigma_p: float = 1.0
    beta: float = 1.0
    chi: float = 1.0
    sigma_n: float = 0.1

    # 파라미터를 벡터로 변환
    def to_vec(self) -> np.ndarray:
        s = lambda p: np.log(p / (1 - p))
        return np.array([s((self.f0 - 5) / 9), np.log(self.bw), s(self.loop_gain / 0.95),
                         np.log(self.v), np.log(self.sigma_p), np.log(self.beta),
                         self.chi, np.log(self.sigma_n)])

    # 벡터를 파라미터로 변환
    @staticmethod
    def from_vec(x: np.ndarray) -> "SGMParams":
        x = np.clip(np.asarray(x, float), -30, 30)
        sg = lambda u: 1 / (1 + np.exp(-u))
        return SGMParams(f0=5 + 9 * sg(x[0]), bw=float(np.exp(x[1])),
                         loop_gain=0.95 * sg(x[2]), v=float(np.exp(x[3])),
                         sigma_p=float(np.exp(x[4])), beta=float(np.exp(x[5])),
                         chi=float(x[6]), sigma_n=float(np.exp(x[7])))

    # 파라미터를 dict로 변환
    def as_dict(self):
        return {k: float(v) for k, v in asdict(self).items()}


# 공진 주파수, 대역폭을 AR(2) 계수로 변환
def ar2_coeffs(f0, bw, fs=FS_SIM):
    r = np.exp(-np.pi * np.asarray(bw) / fs)
    th = 2 * np.pi * np.asarray(f0) / fs
    return 2 * r * np.cos(th), -r ** 2


# 국소 응답 주파수 응답 계산
def local_response(freqs, f0, bw, fs=FS_SIM):
    a1, a2 = ar2_coeffs(f0, bw, fs)
    z1 = np.exp(-2j * np.pi * np.asarray(freqs) / fs)
    return 1.0 / (1 - a1 * z1 - a2 * z1 ** 2)


# 국소 응답 최대 이득 계산
def peak_gain(f0, bw, fs=FS_SIM):
    grid = np.linspace(0.5, 60, 600)
    return float(np.max(np.abs(local_response(grid, f0, bw, fs))))


# 결합 이득 계산
def coupling_g(p: SGMParams) -> float:
    return p.loop_gain / peak_gain(p.f0, p.bw)


# 네트워크 전달함수 계산
def transfer(freqs: np.ndarray, W: np.ndarray, L: np.ndarray, p: SGMParams) -> np.ndarray:
    R = W.shape[0]
    h = local_response(freqs, p.f0, p.bw)
    g = coupling_g(p)
    tau = L / p.v
    C = W[None] * np.exp(-2j * np.pi * freqs[:, None, None] * tau[None])
    A = np.eye(R)[None] - g * h[:, None, None] * C
    return np.linalg.solve(A, np.broadcast_to(np.eye(R), A.shape)) * h[:, None, None]


# 센서 교차스펙트럼 계산
def sensor_spectrum(freqs, W, L, K, p: SGMParams) -> np.ndarray:
    H = transfer(freqs, W, L, p)
    KH = K[None] @ H
    Sy = p.sigma_p ** 2 * KH @ np.conj(np.swapaxes(KH, 1, 2))
    pink = p.beta * np.maximum(freqs, 0.5) ** (-p.chi)
    Sy = Sy + pink[:, None, None] * (K @ K.T)[None]
    M = K.shape[0]
    return Sy + (p.sigma_n ** 2) * np.eye(M)[None]


# Welch 교차스펙트럼 계산
def cross_spectrum(y: np.ndarray, fs: float, nperseg: int | None = None,
                   fmin: float = 2.0, fmax: float = 40.0):
    nperseg = nperseg or int(fs)
    step = nperseg // 2
    win = np.hanning(nperseg)
    scale = 1.0 / (fs * (win ** 2).sum())
    segs = [y[i:i + nperseg] for i in range(0, y.shape[0] - nperseg + 1, step)]
    X = np.fft.rfft(np.stack(segs) * win[None, :, None], axis=1)
    f_all = np.fft.rfftfreq(nperseg, 1 / fs)
    sel = (f_all >= fmin) & (f_all <= fmax)
    X = X[:, sel]
    S = 2 * scale * np.einsum("sfm,sfn->fmn", X, np.conj(X)) / X.shape[0]
    n_eff = max(1.0, len(segs) / 1.9)
    return f_all[sel], S, n_eff


# Whittle 음의 로그우도 계산
def whittle_nll(S_model: np.ndarray, S_data: np.ndarray) -> float:
    sign, logdet = np.linalg.slogdet(S_model)
    tr = np.real(np.trace(np.linalg.solve(S_model, S_data), axis1=1, axis2=2))
    return float(np.mean(logdet.real + tr))


# 초기 파라미터 생성
def init_params(freqs, S_data, K) -> SGMParams:
    psd = np.real(np.einsum("fmm->f", S_data)) / S_data.shape[1]
    band = (freqs >= 5) & (freqs <= 14)
    f0 = float(freqs[band][np.argmax(psd[band])]) if band.any() else 10.0
    lvl = float(np.median(psd))
    return SGMParams(f0=np.clip(f0, 5.5, 13.5), bw=2.0, loop_gain=0.4, v=6.0,
                     sigma_p=np.sqrt(lvl) * 0.05, beta=lvl * 0.5, chi=1.0,
                     sigma_n=np.sqrt(lvl) * 0.3)


# 채널 주성분 투영 행렬 계산
def subspace(S_data, rank):
    ev, U = np.linalg.eigh(np.real(S_data).mean(0))
    return U[:, ::-1][:, :rank]


# 교차스펙트럼을 주성분 공간으로 투영
def project(S, P):
    return np.einsum("mi,fmn,nj->fij", P, S, P)


# 모델/데이터 PSD 비 확인
def psd_ratio(freqs, S_data, W, L, K, p: SGMParams, rank=30):
    P = subspace(S_data, rank)
    Sd = np.real(np.einsum("fii->fi", project(S_data, P)))
    Sm = np.real(np.einsum("fii->fi", sensor_spectrum(freqs, W, L, P.T @ K, p)))
    return float(np.median(Sm / np.maximum(Sd, 1e-30)))


# SGM 파라미터 적합
def fit_sgm(freqs, S_data, W, L, K, init: SGMParams | None = None,
            fix_no_coupling: bool = False, maxiter: int = 200, rank: int | None = 30) -> tuple[SGMParams, float]:
    if rank and rank < S_data.shape[1]:
        P = subspace(S_data, rank)
        S_data, K = project(S_data, P), P.T @ K
    p0 = init or init_params(freqs, S_data, K)
    x0 = p0.to_vec()
    if fix_no_coupling:
        free = np.array([0, 1, 4, 5, 6, 7])
    else:
        free = np.arange(8)

    # 최적화 벡터를 파라미터로 변환
    def unpack(z):
        x = x0.copy()
        x[free] = z
        p = SGMParams.from_vec(x)
        if fix_no_coupling:
            p.loop_gain = 0.0
        return p

    # 목적함수 계산
    def obj(z):
        try:
            val = whittle_nll(sensor_spectrum(freqs, W, L, K, unpack(z)), S_data)
        except np.linalg.LinAlgError:
            return 1e10
        return val if np.isfinite(val) else 1e10

    best = None
    starts = [x0[free]]
    if not fix_no_coupling:
        alt = x0.copy()
        alt[2], alt[3] = 0.8, np.log(9.0)
        starts.append(alt[free])
    for z0 in starts:
        res = minimize(obj, z0, method="L-BFGS-B", options={"maxiter": maxiter})
        if best is None or res.fun < best.fun:
            best = res
    return unpack(best.x), float(best.fun)


# 주어진 파라미터의 NLL 계산
def evaluate_nll(freqs, S_data, W, L, K, p: SGMParams) -> float:
    return whittle_nll(sensor_spectrum(freqs, W, L, K, p), S_data)

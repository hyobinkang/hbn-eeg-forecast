# 커넥톰 전파 계산과 두피 템플릿 생성

from __future__ import annotations

import numpy as np

FS_SIM = 500.0


# 시뮬레이션 샘플을 EEG 샘플링으로 솎기
def _decim(fs_out: float) -> int:
    q = FS_SIM / fs_out
    if abs(q - round(q)) > 1e-9:
        raise ValueError(f"EEG fs={fs_out}: 500의 약수여야 합니다 (예: 100, 125, 250, 500)")
    return int(round(q))


# 섬유 길이를 지연 샘플 수로 변환
def delays_samples(L_m: np.ndarray, v: float) -> np.ndarray:
    return np.maximum(np.rint(L_m / v * FS_SIM).astype(int), 1)


# 지연 결합 네트워크 영역 활동 계산
def simulate_sources(W, L_m, v, g, a1, a2, n_steps, inputs, batch):
    R = W.shape[0]
    D = delays_samples(L_m, v)
    pad = int(D.max()) + 2
    X = np.zeros((n_steps + pad, batch, R))
    cols = np.arange(R)[None, :]
    a1 = np.broadcast_to(a1, (R,))
    a2 = np.broadcast_to(a2, (R,))
    gW = g * W
    for t in range(pad, n_steps + pad):
        coup = np.einsum("ij,ijb->bi", gW, X[t - D, :, cols])
        X[t] = a1 * X[t - 1] + a2 * X[t - 2] + coup + inputs[t - pad]
    return X[pad:]


# 국소 응답 계수와 결합 정규화 계산
def local_coeffs(tau_local, f_local=0.0):
    rho = float(np.exp(-1.0 / (tau_local * FS_SIM)))
    if f_local <= 0:
        return rho, 0.0, 1.0 - rho
    a1 = 2 * rho * np.cos(2 * np.pi * f_local / FS_SIM)
    a2 = -rho ** 2
    z = np.exp(-2j * np.pi * np.linspace(0.0, 60.0, 1201) / FS_SIM)
    peak = np.max(np.abs(1.0 / (1 - a1 * z - a2 * z ** 2)))
    return float(a1), float(a2), float(1.0 / peak)


# 진입 영역별 두피 템플릿 생성
def event_templates(W, L_m, K, v, fs_out, n_samples, tau_local=0.075, gain=0.86,
                    width_s=0.01, regions=None, f_local=0.0) -> np.ndarray:
    R = W.shape[0]
    regions = list(range(R)) if regions is None else list(regions)
    q = _decim(fs_out)
    n = n_samples * q
    a1, a2, norm = local_coeffs(tau_local, f_local)
    U = np.zeros((n, len(regions), R))
    w = max(1, int(round(width_s * FS_SIM)))
    for b, k in enumerate(regions):
        U[:w, b, k] = 1.0
    x = simulate_sources(W, L_m, v, gain * norm, a1, a2, n, U, len(regions))[::q]
    return np.einsum("tbr,mr->btm", x[:n_samples], K)

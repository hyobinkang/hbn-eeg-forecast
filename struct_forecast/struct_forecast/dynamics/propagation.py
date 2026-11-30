"""영역 k에서 시작한 활동의 두피 템플릿 G_k(t)를 만든다.

500 Hz로 시뮬레이션한 뒤 EEG fs로 솎는다.

    e_i[t] = rho * e_i[t-1] + kappa * sum_j W_ij * e_j[t - d_ij] + u_i[t]
    rho = exp(-1 / (tau_local * 500)), kappa = gain * (1 - rho), d_ij = round(L_ij / v * 500)
    G_k(t) = K @ e(t)

W, L은 조건별 구조다. v는 휴지기로 적합한 전도속도다.
tau_local, gain은 집단 공통값이다. 과제 이벤트로 학습하지 않는다.
"""
from __future__ import annotations

import numpy as np

FS_SIM = 500.0


def _decim(fs_out: float) -> int:
    q = FS_SIM / fs_out
    if abs(q - round(q)) > 1e-9:
        raise ValueError(f"EEG fs={fs_out}: 500의 약수여야 합니다 (예: 100, 125, 250, 500)")
    return int(round(q))


def delays_samples(L_m: np.ndarray, v: float) -> np.ndarray:
    return np.maximum(np.rint(L_m / v * FS_SIM).astype(int), 1)


def simulate_sources(W, L_m, v, g, a1, a2, n_steps, inputs, batch):
    """잡음 없는 선형 지연 네트워크. 출력은 (n_steps, batch, R)이다."""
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


def event_templates(W, L_m, K, v, fs_out, n_samples, tau_local=0.075, gain=0.86,
                    width_s=0.01, regions=None) -> np.ndarray:
    """후보 영역별 두피 템플릿. 출력은 (R, n_samples, M)이고 t=0이 이벤트 시작이다."""
    R = W.shape[0]
    regions = list(range(R)) if regions is None else list(regions)
    q = _decim(fs_out)
    n = n_samples * q
    rho = float(np.exp(-1.0 / (tau_local * FS_SIM)))
    U = np.zeros((n, len(regions), R))
    w = max(1, int(round(width_s * FS_SIM)))
    for b, k in enumerate(regions):
        U[:w, b, k] = 1.0
    x = simulate_sources(W, L_m, v, gain * (1 - rho), rho, 0.0, n, U, len(regions))[::q]
    return np.einsum("tbr,mr->btm", x[:n_samples], K)

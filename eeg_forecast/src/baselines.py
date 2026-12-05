"""Baseline: 딥러닝 모델이 최소한 이겨야 하는 단순 예측들.

- persistence: 미래 = 마지막 값 그대로
- zero:        미래 = 0 (z-score 했으니 '평균')
- VAR(p):      과거 p칸의 모든 채널 값으로 다음 1칸을 선형 예측, 이를 반복해서 H칸 예측
               채널 간 선형 관계를 쓰는 고전 모델이라, 딥러닝이 이걸 못 이기면 의미가 약함
"""
import numpy as np
import torch


def persistence(x, horizon):
    return x[:, -1:, :].expand(-1, horizon, -1)


def zero(x, horizon):
    return torch.zeros(x.shape[0], horizon, x.shape[2], dtype=x.dtype, device=x.device)


class VAR:
    def __init__(self, order=10, ridge=1.0):
        self.p, self.ridge, self.A = order, ridge, None

    def fit(self, dataset, n_windows=5000, seed=0):
        """학습 세트 창들에서 (과거 p칸 → 다음 1칸) 쌍을 모아 ridge 회귀로 계수 추정."""
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(dataset), min(n_windows, len(dataset)), replace=False)
        C = dataset.n_channels
        D = self.p * C + 1
        XtX = torch.zeros(D, D, dtype=torch.float64)
        XtY = torch.zeros(D, C, dtype=torch.float64)
        for i in idx:
            past, fut, _ = dataset[i]
            s = torch.cat([past, fut]).double()            # (L, C)
            ts = torch.arange(self.p, len(s), 4)            # 4칸 간격으로 표본 (속도)
            lags = torch.stack([s[ts - k] for k in range(1, self.p + 1)], dim=1)   # (n, p, C)
            feat = torch.cat([lags.reshape(len(ts), -1),
                              torch.ones(len(ts), 1, dtype=torch.float64)], dim=1)
            XtX += feat.T @ feat
            XtY += feat.T @ s[ts]
        XtX += self.ridge * torch.eye(D, dtype=torch.float64)
        self.A = torch.linalg.solve(XtX, XtY).float()       # (D, C)
        return self

    @torch.no_grad()
    def predict(self, x, horizon):
        A = self.A.to(x.device)
        hist = x[:, -self.p:, :].float()
        outs = []
        for _ in range(horizon):
            feat = torch.cat([hist.flip(1).reshape(x.shape[0], -1),
                              torch.ones(x.shape[0], 1, device=x.device)], dim=1)
            nxt = feat @ A                                  # (B, C)
            outs.append(nxt)
            hist = torch.cat([hist[:, 1:], nxt[:, None]], dim=1)
        return torch.stack(outs, dim=1)

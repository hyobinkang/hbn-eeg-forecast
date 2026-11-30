"""팀 데이터 모델을 같은 형식으로 감싼다.

predict(ctx)는 첫 40 ms (n, L, C)를 받아 이후 300 ms (n, H, C)를 낸다.
delta(x)는 predict(x) - predict(0)이다. 구조 보정에서 데이터 모델이 이어 그린 몫을 뺄 때 쓴다.

TeamAR: 팀 SubjectAR. 휴지기 fit_sec초로 채널별 AR(p)를 적합한다.
TeamNN: 팀 TaskForecaster 체크포인트. ar_residual 모드면 같은 사람 AR 계수를 같이 넣는다.
"""
from __future__ import annotations

import numpy as np


class TeamAR:
    def __init__(self, team, segs, sfreq, H, order=10, fit_sec=60.0):
        self.name = f"ar{order}_{int(fit_sec)}s"
        self.H = H
        self.m = team.tb.SubjectAR(order=order).fit(team.tb.take_chunks(segs, int(fit_sec * sfreq)), H)
        self.coef = self.m.A                                    # (C, p+1)

    def predict(self, ctx, H=None):
        with np.errstate(all="ignore"):
            p = self.m.predict(ctx.astype(np.float32), H or self.H)
        return np.nan_to_num(p, nan=0.0, posinf=1e6, neginf=-1e6)

    def delta(self, x):
        return self.predict(x) - self.predict(np.zeros_like(x))


class TeamNN:
    """팀 신경망 체크포인트. spatial='gcn'은 아직 지원하지 않는다."""

    def __init__(self, team, run_dir, ar: TeamAR, device=None):
        import importlib
        import torch
        tt = importlib.import_module("src.task_train")
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(f"{run_dir}/best.pt", map_location=self.device, weights_only=False)
        a = ck["args"]
        if a.get("spatial") == "gcn":
            raise NotImplementedError("spatial=gcn 체크포인트는 구조 adj 연결 후 지원")
        self.model = tt.TaskForecaster(len(ck["ch_names"]), ck["context"], ck["horizon"],
                                       mode=a["mode"], spatial=a["spatial"]).to(self.device)
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        self.ch_names = list(ck["ch_names"])
        self.mode = a["mode"]
        self.name = f"nn_{a['mode']}_{a['spatial']}"
        self.coef = torch.from_numpy(ar.coef).to(self.device)

    def predict(self, ctx, H=None):
        t = self.torch
        with t.no_grad():
            x = t.from_numpy(ctx.astype(np.float32)).to(self.device)
            c = self.coef[None].expand(len(x), -1, -1) if self.mode == "ar_residual" else None
            out = []
            for i in range(0, len(x), 256):
                out.append(self.model(x[i:i + 256], None if c is None else c[i:i + 256]).float().cpu().numpy())
        return np.concatenate(out)

    def delta(self, x):
        return self.predict(x) - self.predict(np.zeros_like(x))

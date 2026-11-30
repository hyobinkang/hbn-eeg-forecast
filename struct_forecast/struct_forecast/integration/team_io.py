"""팀 레포(hbn-eeg-forecast)의 데이터 읽기와 채점을 그대로 쓴다.

에포크, z-score, 잡음 제외, AR, scores()는 팀 코드를 import한다.
여기서는 경로와 피험자 ID만 맞춘다.
"""
from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np


class TeamRepo:
    def __init__(self, root: str, config: str = "configs/task.yaml"):
        self.root = Path(root).resolve()
        if not (self.root / "src" / "task_baselines.py").exists():
            raise FileNotFoundError(f"{self.root}: 팀 레포(src/task_baselines.py)가 아닙니다")
        if str(self.root) not in sys.path:
            sys.path.insert(0, str(self.root))
        self.tb = importlib.import_module("src.task_baselines")
        cfg = importlib.import_module("src.config").load_config(str(self.root / config))
        p = cfg["paths"]
        self.task_epochs = self._abs(p.get("task_epochs_root", "data/task_epochs"))
        self.prep_npy = self._abs(p.get("prep_npy", "data/prep_npy"))
        self.sfreq = float(cfg["preprocess"]["sfreq"])

    def _abs(self, p):
        p = Path(p)
        return p if p.is_absolute() else self.root / p

    def splits(self, path="runs_full/splits.json") -> dict:
        """피험자 ID별 분할. sub- 접두어는 뺀다."""
        sj = json.loads(self._abs(path).read_text())
        return {s.replace("sub-", ""): k for k in ("train", "val", "test") for s in sj.get(k, [])}

    def exclude(self, path="data_lists/task_exclude.txt") -> set:
        return {s.replace("sub-", "") for s in self.tb.load_exclude(str(self._abs(path)))}

    def epochs(self, sub: str, L: int, H: int, reject_z: float = 8.0):
        """팀 test_on_task와 같게 처리한다.

        과제 통계로 z-score하고 입력+정답 구간에서 |z|>reject_z인 에포크를 뺀다.
        pre, ctx, y, ch_names, ch_std, sfreq, n_all을 반환한다.
        """
        f = self.task_epochs / f"sub-{sub}.npz"
        if not f.exists():
            return None
        x, sfreq, times, ch, d = self.tb.load_epochs(f)
        mu, sd = d["ch_mean"].astype(np.float32), d["ch_std"].astype(np.float32)
        x = self.tb.zscore(x, mu, sd)
        t_on = int(np.argmin(np.abs(times)))
        n_all = len(x)
        if reject_z > 0:
            x = x[np.abs(x[:, t_on:t_on + L + H, :]).max((1, 2)) <= reject_z]
        return {"pre": x[:, :t_on], "ctx": x[:, t_on:t_on + L], "y": x[:, t_on + L:t_on + L + H],
                "ch_names": ch, "ch_std": sd, "sfreq": sfreq, "n_all": n_all}

    def rest(self, sub: str, cond: str | None = None):
        """휴지기 구간 목록과 채널 이름. cond는 None, eyes_open, eyes_closed 중 하나다."""
        return self.tb.resting_segments(self.prep_npy, f"sub-{sub}", cond)

    def scores(self, pred, y) -> dict:
        return self.tb.scores(pred, y)

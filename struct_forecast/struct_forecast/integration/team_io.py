# 팀 레포 데이터 읽기와 채점

from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np


# 팀 레포 접근
class TeamRepo:
    # 팀 설정과 경로 읽기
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

    # 레포 기준 절대 경로
    def _abs(self, p):
        p = Path(p)
        return p if p.is_absolute() else self.root / p

    # 분할 읽기
    def splits(self, path="runs_full/splits.json") -> dict:
        sj = json.loads(self._abs(path).read_text())
        return {s.replace("sub-", ""): k for k in ("train", "val", "test") for s in sj.get(k, [])}

    # 제외 목록 읽기
    def exclude(self, path="data_lists/task_exclude.txt") -> set:
        return {s.replace("sub-", "") for s in self.tb.load_exclude(str(self._abs(path)))}

    # 과제 에포크 읽기와 정규화
    def epochs(self, sub: str, L: int, H: int, reject_z: float = 8.0):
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

    # 휴지기 구간 읽기
    def rest(self, sub: str, cond: str | None = None):
        return self.tb.resting_segments(self.prep_npy, f"sub-{sub}", cond)

    # 팀 채점 함수 호출
    def scores(self, pred, y) -> dict:
        return self.tb.scores(pred, y)

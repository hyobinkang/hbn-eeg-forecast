"""전처리된 .npz → 학습용 (과거, 미래) 창.

핵심 규칙
- 사람 단위로 train/val/test 분할 (같은 사람이 양쪽에 섞이면 점수가 부풀려짐)
- 창은 한 구간(눈 뜸 또는 눈 감음) 안에서만 자름 (구간 경계를 넘으면 안 됨)
- 사람·채널별 z-score (사람마다 신호 크기가 달라서)
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

COND_ID = {"eyes_open": 0, "eyes_closed": 1}


def subject_split(prep_root, val_frac, test_frac, seed, save_to=None, max_bads=None, subjects_file=None):
    """사람 단위 분할.

    max_bads: 불량 채널이 그보다 많은 사람은 품질 문제로 제외.
    subjects_file: participant_id 열이 있는 CSV. 주면 그 목록에 있는 사람만 사용
                   (예: 팀의 EEG+dMRI 코호트 목록).
    """
    files = sorted(Path(prep_root).glob("sub-*.meta.npz"))   # 지연 로딩용 변환본
    lazy = bool(files)
    if not lazy:
        files = sorted(Path(prep_root).glob("sub-*.npz"))      # 기존 전처리 npz
    stem = (lambda f: f.name[:-len(".meta.npz")]) if lazy else (lambda f: f.stem)
    if subjects_file:
        with open(subjects_file, newline="") as f:
            import csv as _csv
            wanted = {("sub-" + r["participant_id"]).replace("sub-sub-", "sub-")
                      for r in _csv.DictReader(f)}
        before = len(files)
        files = [f for f in files if stem(f) in wanted]
        print(f"코호트 필터({Path(subjects_file).name}): 전처리된 {before}명 중 {len(files)}명 사용")
    subs, excluded = [], []
    for f in files:
        d = np.load(f)
        n_bads = int(d["bads_n"]) if lazy else len(d["bads"])
        if max_bads is not None and n_bads > max_bads:
            excluded.append(f"{stem(f)}({n_bads}개)")
        else:
            subs.append(stem(f))
    if excluded:
        print(f"품질 제외 (불량 채널 > {max_bads}): {excluded}")
    if len(subs) < 3:
        raise SystemExit(f"분할할 사람이 {len(subs)}명뿐이에요 (train/val/test에 최소 3명 필요). "
                         f"prep 폴더와 max_bad_channels 기준을 확인하세요.")
    rng = np.random.default_rng(seed)
    rng.shuffle(subs)
    n_test = max(1, round(len(subs) * test_frac))
    n_val = max(1, round(len(subs) * val_frac))
    split = {"test": sorted(subs[:n_test]),
             "val": sorted(subs[n_test:n_test + n_val]),
             "train": sorted(subs[n_test + n_val:])}
    if save_to:
        Path(save_to).write_text(json.dumps(split, indent=1))
    return split


class EEGWindows(Dataset):
    def __init__(self, prep_root, subjects, cfg, max_windows=None, seed=0):
        w = cfg["windows"]
        self.signals, self.index = [], []   # index: (사람 번호, 시작 칸, 조건)
        self.ch_names = None
        for si, sub in enumerate(subjects):
            d = np.load(Path(prep_root) / f"{sub}.npz")
            sf = float(d["sfreq"])
            self.past = int(round(w["past_sec"] * sf))
            self.future = int(round(w["future_sec"] * sf))
            stride = int(round(w["stride_sec"] * sf))
            x = d["data"].astype(np.float32)
            if self.ch_names is None:
                self.ch_names = [str(c) for c in d["ch_names"]]
            elif [str(c) for c in d["ch_names"]] != self.ch_names:
                raise ValueError(f"{sub}: 채널 순서가 다름")

            # 사람·채널별 z-score: 이 사람이 실제로 쓰는 구간들로 통계 계산
            used = np.concatenate([x[:, s:e] for s, e in zip(d["seg_start"], d["seg_end"])], axis=1)
            mu, sd = used.mean(1, keepdims=True), used.std(1, keepdims=True) + 1e-6
            x = (x - mu) / sd
            self.signals.append(torch.from_numpy(x.T.copy()))   # (시간, 채널)

            L = self.past + self.future
            for s, e, c in zip(d["seg_start"], d["seg_end"], d["seg_cond"]):
                for t in range(s, e - L + 1, stride):
                    if np.abs(x[:, t:t + L]).max() <= w["reject_z"]:   # 큰 잡음 창 버림
                        self.index.append((si, t, COND_ID[str(c)]))
        if max_windows and len(self.index) > max_windows:
            rng = np.random.default_rng(seed)
            keep = rng.choice(len(self.index), max_windows, replace=False)
            self.index = [self.index[i] for i in sorted(keep)]

    @property
    def n_channels(self):
        return len(self.ch_names)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        si, t, c = self.index[i]
        seg = self.signals[si][t:t + self.past + self.future]
        return seg[:self.past], seg[self.past:], c


class LazyEEGWindows(Dataset):
    """convert_prep.py 결과(npy + meta)를 쓰는 지연 로딩 버전.

    EEGWindows와 같은 창·같은 거르기 규칙이지만, 신호를 메모리에 올리지 않고
    디스크(float16, z-score 완료)에서 창 단위로 읽는다. 수백~수천 명도 RAM 걱정 없음.
    """

    def __init__(self, prep_root, subjects, cfg, max_windows=None, seed=0):
        w = cfg["windows"]
        self.root = Path(prep_root)
        self.files, self.index = [], []
        self.ch_names = None
        self._mm = {}   # 사람별 memmap 캐시 (프로세스마다 따로 열림)
        for si, sub in enumerate(subjects):
            meta = np.load(self.root / f"{sub}.meta.npz")
            sf = float(meta["sfreq"])
            self.past = int(round(w["past_sec"] * sf))
            self.future = int(round(w["future_sec"] * sf))
            stride = int(round(w["stride_sec"] * sf))
            names = [str(c) for c in meta["ch_names"]]
            if self.ch_names is None:
                self.ch_names = names
            elif names != self.ch_names:
                raise ValueError(f"{sub}: 채널 순서가 다름")
            self.files.append(self.root / f"{sub}.npy")
            bad_cum = meta["bad_cum"]
            L = self.past + self.future
            for s_, e_, c in zip(meta["seg_start"], meta["seg_end"], meta["seg_cond"]):
                for t in range(int(s_), int(e_) - L + 1, stride):
                    if bad_cum[t + L] - bad_cum[t] == 0:   # 창 안에 |z|>기준 시점 없음
                        self.index.append((si, t, COND_ID[str(c)]))
        if max_windows and len(self.index) > max_windows:
            rng = np.random.default_rng(seed)
            keep = rng.choice(len(self.index), max_windows, replace=False)
            self.index = [self.index[i] for i in sorted(keep)]

    @property
    def n_channels(self):
        return len(self.ch_names)

    def __len__(self):
        return len(self.index)

    def _data(self, si):
        mm = self._mm.get(si)
        if mm is None:
            mm = np.load(self.files[si], mmap_mode="r")
            self._mm[si] = mm
        return mm

    def __getitem__(self, i):
        si, t, c = self.index[i]
        seg = np.asarray(self._data(si)[t:t + self.past + self.future], dtype=np.float32)
        seg = torch.from_numpy(seg)
        return seg[:self.past], seg[self.past:], c


def make_windows_dataset(prep_root, subjects, cfg, max_windows=None, seed=0):
    """config의 windows.lazy에 따라 일반/지연 로딩 데이터셋 선택."""
    cls = LazyEEGWindows if cfg["windows"].get("lazy") else EEGWindows
    return cls(prep_root, subjects, cfg, max_windows=max_windows, seed=seed)

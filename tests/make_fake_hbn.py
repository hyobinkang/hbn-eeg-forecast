"""HBN RestingState와 같은 형식의 가짜 데이터 만들기 (파이프라인 검증용).

진짜와 같은 것: EEGLAB .set, 129채널(E1..E128 + Cz), Cz 기준(Cz=0), 500Hz,
                 BIDS 폴더 구조, events.tsv 구조(눈 뜸 20초 / 감음 40초 반복)
가짜인 것: 신호 내용. 뇌 안 신호원 몇 개(알파·세타 진동 + 잡음)를 두피 전극에 섞은 것.

    python tests/make_fake_hbn.py --out data_fake/bids --n 6
"""
import argparse
from pathlib import Path

import mne
import numpy as np
from scipy.signal import lfilter

mne.set_log_level("ERROR")
SF = 500
DUR = 360.0


def events_rows():
    rows = [(0.0, "break cnt", "break cnt"), (1.288, "resting_start", "90")]
    t = 47.84
    for k in range(5):
        rows += [(t, "instructed_toOpenEyes", "20"), (t + 20, "instructed_toCloseEyes", "30")]
        t += 60
    rows += [(t, "instructed_toOpenEyes", "20"), (t + 4.5, "break cnt", "break cnt")]
    return rows


def ar2(n, f, r, rng):
    """주파수 f Hz로 진동하는 AR(2) 신호 (뇌파 리듬 흉내)."""
    w = 2 * np.pi * f / SF
    return lfilter([1], [1, -2 * r * np.cos(w), r * r], rng.standard_normal(n))


def make_subject(rng, n_src=12):
    montage = mne.channels.make_standard_montage("GSN-HydroCel-129")
    pos = np.array([montage.get_positions()["ch_pos"][c] for c in montage.ch_names])
    n = int(DUR * SF)

    # 눈 감은 구간은 알파 진폭 크게
    eyes_closed = np.zeros(n)
    for t, v, _ in events_rows():
        if v == "instructed_toCloseEyes":
            eyes_closed[int(t * SF):int((t + 40) * SF)] = 1

    src_pos = rng.normal(size=(n_src, 3)) * 0.03 + np.array([0, 0, 0.04])
    sources = []
    for i in range(n_src):
        if i < 5:
            s = ar2(n, rng.uniform(9, 11), 0.995, rng) * (1 + 2 * eyes_closed)
        elif i < 9:
            s = ar2(n, rng.uniform(5, 7), 0.99, rng)
        else:
            s = np.cumsum(rng.standard_normal(n)) * 0.02  # 느린 성분
            s -= np.convolve(s, np.ones(SF) / SF, mode="same")
        # 연결 흉내: 신호원 i가 i-1을 20ms 늦게 따라감
        if 0 < i < 9:
            s = s + 0.6 * np.roll(sources[i - 1], int(0.02 * SF))
        sources.append(s / s.std())
    S = np.array(sources)

    # 신호원 → 전극 섞기 (거리가 가까울수록 크게) = lead field 흉내
    d = np.linalg.norm(pos[:, None, :] - src_pos[None], axis=2)
    L = 1 / (d ** 2 + 1e-3)
    X = L @ S
    X = X / X.std() * 20e-6                               # 약 20µV
    X += 3e-6 * rng.standard_normal(X.shape)              # 전극 잡음
    X += 5e-6 * np.sin(2 * np.pi * 60 * np.arange(n) / SF)  # 60Hz 전원 잡음
    X[rng.integers(0, 128)] *= 15                          # 불량 채널 1개
    cz = montage.ch_names.index("Cz")
    X = X - X[cz]                                          # Cz 기준 → Cz = 0
    info = mne.create_info(montage.ch_names, SF, "eeg")
    return mne.io.RawArray(X, info)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_fake/bids")
    ap.add_argument("--n", type=int, default=6)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    root = Path(args.out) / "ds005505"
    for k in range(args.n):
        sub = f"sub-FAKE{k:03d}"
        d = root / sub / "eeg"
        d.mkdir(parents=True, exist_ok=True)
        base = d / f"{sub}_task-RestingState"
        raw = make_subject(rng)
        mne.export.export_raw(f"{base}_eeg.set", raw, fmt="eeglab", overwrite=True)
        with open(f"{base}_events.tsv", "w") as f:
            f.write("onset\tduration\tsample\tvalue\tevent_code\n")
            for t, v, c in events_rows():
                f.write(f"{t}\tn/a\t{int(t * SF)}\t{v}\t{c}\n")
        print(sub, "생성")


if __name__ == "__main__":
    main()

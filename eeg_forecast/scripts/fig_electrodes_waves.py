"""발표 1.1용 그림: 머리 위 전극 129개 배치 + 실제 파형 몇 줄.

사용 (서버, eeg_forecast 폴더에서):
    conda run -n eeg python scripts/fig_electrodes_waves.py \
        --npy data/prep_npy/<대상자>.npy --start 60 --out fig_electrodes_waves.png

입력: 전처리된 뇌파 (시간 x 129), 250 Hz, 전극 순서 E1..E128, Cz.
그림 안에 글자는 시간 눈금 하나만 넣는다 (서버에 한글 글꼴이 없어도 깨지지 않게).
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np

FS = 250
# 보여줄 전극: 앞(Fz), 왼쪽(C3), 오른쪽(C4), 뒤쪽 위(Pz), 뒤통수(Oz)
PICKS = ["E11", "E36", "E104", "E62", "E75"]
COLORS = ["#0B6E6E", "#C2410C", "#3F6F8F", "#8A6FB0", "#B8860B"]


def positions_2d():
    """전극 3D 좌표를 위에서 내려다본 평면 좌표로 편다 (정수리가 가운데, 코가 위)."""
    mont = mne.channels.make_standard_montage("GSN-HydroCel-129")
    pos = mont.get_positions()["ch_pos"]
    names = mont.ch_names
    xyz = np.array([pos[n] for n in names])
    xyz = xyz - xyz.mean(0) * [1, 1, 0]          # 좌우·앞뒤 중심 맞춤
    r = np.linalg.norm(xyz, axis=1)
    polar = np.arccos(np.clip(xyz[:, 2] / r, -1, 1))   # 정수리에서 내려온 각도
    az = np.arctan2(xyz[:, 1], xyz[:, 0])
    xy = np.c_[polar * np.cos(az), polar * np.sin(az)]
    return names, xy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npy", required=True)
    ap.add_argument("--start", type=float, default=60.0, help="보여줄 구간의 시작 (초)")
    ap.add_argument("--dur", type=float, default=2.0, help="보여줄 길이 (초)")
    ap.add_argument("--out", default="fig_electrodes_waves.png")
    a = ap.parse_args()

    x = np.load(a.npy, mmap_mode="r")
    assert x.shape[1] == 129, f"전극 수가 129가 아님: {x.shape}"
    i0 = int(a.start * FS)
    n = int(a.dur * FS)
    assert i0 + n <= x.shape[0], f"구간이 녹화 길이({x.shape[0] / FS:.0f}초)를 넘음"
    seg = np.asarray(x[i0:i0 + n], dtype=np.float32)

    names, xy = positions_2d()
    idx = [names.index(p) for p in PICKS]

    fig = plt.figure(figsize=(7.5, 4.6))
    axh = fig.add_axes([0.01, 0.04, 0.42, 0.92])
    axw = fig.add_axes([0.47, 0.06, 0.52, 0.88])

    # ---- 머리와 전극
    th = np.linspace(0, 2 * np.pi, 200)
    head_r = np.linalg.norm(xy, axis=1).max() * 1.05   # 전극 전부를 감싸는 둘레 (얼굴·목 쪽 전극 포함)
    R = head_r * 1.1
    axh.plot(head_r * np.cos(th), head_r * np.sin(th), color="#555555", lw=1.6)
    axh.plot([-0.2, 0, 0.2], [head_r * 0.995, head_r * 1.1, head_r * 0.995], color="#555555", lw=1.6)  # 코
    for sx in (-1, 1):                            # 귀
        axh.plot(sx * (head_r + 0.09 * np.sin(th[:100])), 0.28 * np.cos(th[:100]), color="#555555", lw=1.6)
    axh.scatter(xy[:, 0], xy[:, 1], s=26, color="#B9C0BD", zorder=2, linewidths=0)
    for k, c in zip(idx, COLORS):
        axh.scatter(xy[k, 0], xy[k, 1], s=150, color=c, zorder=3, edgecolors="white", linewidths=1.5)
    axh.set_xlim(-R, R)
    axh.set_ylim(-R, R * 1.04)
    axh.set_aspect("equal")
    axh.axis("off")

    # ---- 파형 (위에서부터 PICKS 순서)
    t = np.arange(n) / FS
    step = 6.0                                    # 줄 간격 (전극별로 크기를 맞춘 값 기준)
    for row, (k, c) in enumerate(zip(idx, COLORS)):
        y = seg[:, k] - seg[:, k].mean()
        axw.plot(t, y - row * step, color=c, lw=1.6)
        axw.scatter([-0.06 * a.dur], [-row * step], s=150, color=c, clip_on=False, edgecolors="white", linewidths=1.5)
    y_bot = -(len(idx) - 1) * step - step * 0.75
    axw.plot([0, 0.5], [y_bot, y_bot], color="#1A1A1A", lw=2.5)
    axw.text(0.25, y_bot - step * 0.12, "0.5 s", ha="center", va="top", fontsize=20, color="#1A1A1A")
    axw.set_xlim(-0.1 * a.dur, a.dur)
    axw.set_ylim(y_bot - step * 0.6, step * 0.75)
    axw.axis("off")

    fig.savefig(a.out, dpi=300, facecolor="white")
    print(f"saved {a.out}  ({a.npy}, {a.start:.0f}-{a.start + a.dur:.0f} s)")
    print("표시한 전극:", ", ".join(PICKS), "(앞, 왼쪽, 오른쪽, 뒤쪽 위, 뒤통수)")


if __name__ == "__main__":
    main()

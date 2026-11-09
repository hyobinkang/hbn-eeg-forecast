"""HBN RestingState 전처리: .set → 사람당 .npz 1개.

순서 (각 단계 이유는 주석 참고)
  1. 읽기 + 전극 위치(GSN-HydroCel-129) 붙이기
  2. 대역통과 필터 1–45Hz (+ 60Hz 노치)
  3. 불량 채널 찾아서 주변 채널로 보간
  4. 평균 기준으로 바꾸기
  5. 250Hz로 다운샘플
  6. events.tsv로 눈 감음/뜸 구간 잘라내기
  7. 저장: data (채널, 시간), 구간 목록

사용:
    python -m src.preprocess --config configs/default.yaml            # 전부
    python -m src.preprocess --config configs/default.yaml --index 3  # 3번째 파일만 (여러 Job으로 나눌 때)
"""
import argparse
import csv
import json
from pathlib import Path

import mne
import numpy as np

from src.config import find_sets, load_config

mne.set_log_level("WARNING")

OPEN, CLOSE = "instructed_toOpenEyes", "instructed_toCloseEyes"
COND_NAME = {OPEN: "eyes_open", CLOSE: "eyes_closed"}


def read_segments(events_tsv, skip_sec):
    """events.tsv에서 눈 뜸/감음 구간을 (시작초, 끝초, 조건)으로.

    구간 = 지시 음성 시각 + skip_sec  ~  다음 이벤트 시각
    resting_start ~ 첫 지시 사이는 상태가 확실하지 않아 쓰지 않음.
    """
    with open(events_tsv) as f:
        ev = [(float(r["onset"]), r["value"]) for r in csv.DictReader(f, delimiter="\t")]
    ev.sort()
    segs = []
    for (t, v), (t_next, _) in zip(ev, ev[1:]):
        if v in COND_NAME:
            start = t + skip_sec
            if t_next - start > 1.0:
                segs.append((start, t_next, COND_NAME[v]))
    return segs


def find_bad_channels(raw, z_thr):
    """채널별 로그 분산의 robust z-score로 불량 채널 찾기 (Cz 제외: 기준 전극이라 0).

    분산이 '큰' 쪽만 본다. Cz 기준 녹화에선 Cz 주변 전극(E7, E31, E55, E80, E106 등)이
    원래 작게 찍혀서, 작은 쪽까지 보면 멀쩡한 채널을 불량으로 잘못 판정함.
    """
    picks = [c for c in raw.ch_names if c != "Cz"]
    x = raw.get_data(picks=picks)
    logvar = np.log(x.var(axis=1) + 1e-20)
    med = np.median(logvar)
    mad = np.median(np.abs(logvar - med)) * 1.4826 + 1e-12
    z = (logvar - med) / mad
    flat = x.std(axis=1) < 1e-8  # 거의 0인 채널 (단위: V)
    return [picks[i] for i in np.where((z > z_thr) | flat)[0]]


def preprocess_one(set_path: Path, cfg, out_root: Path):
    p = cfg["preprocess"]
    sub = set_path.name.split("_")[0]
    out = out_root / f"{sub}.npz"
    if out.exists():
        return f"{sub} skip (이미 있음)"

    events_tsv = Path(str(set_path).replace("_eeg.set", "_events.tsv"))
    segs = read_segments(events_tsv, p["skip_after_instruction"])
    segs = [s for s in segs if s[2] in p["conditions"]]
    if not segs:
        return f"{sub} 구간 없음 → 제외"

    # 1. 읽기 + 전극 위치
    raw = mne.io.read_raw_eeglab(set_path, preload=True)
    if len(raw.ch_names) != 129:   # 녹화 실패 데이터 (예: 전극 6개만 기록된 사람)
        return f"{sub} 채널 {len(raw.ch_names)}개 (129개 기준 미달) → 제외"
    raw.set_montage(mne.channels.make_standard_montage("GSN-HydroCel-129"), on_missing="warn")

    # 필요한 시간대만 남겨서 메모리·시간 절약 (앞뒤 여유 2초는 필터 가장자리 효과 방지)
    t0 = max(0.0, segs[0][0] - 2.0)
    t1 = min(raw.times[-1], segs[-1][1] + 2.0)
    raw.crop(t0, t1)
    segs = [(s - t0, e - t0, c) for s, e, c in segs]

    # 2. 필터: 1Hz 아래 드리프트, 45Hz 위 근육 잡음 제거
    raw.filter(p["l_freq"], p["h_freq"], picks="eeg")
    if p.get("notch") and p["notch"] < raw.info["sfreq"] / 2:
        raw.notch_filter(p["notch"], picks="eeg")

    # 3. 불량 채널 보간
    bads = find_bad_channels(raw, p["bad_channel_z"])
    raw.info["bads"] = bads
    if bads:
        raw.interpolate_bads(reset_bads=True)

    # 4. 평균 기준 (Cz 포함)
    if p["reference"] == "average":
        raw.set_eeg_reference("average", projection=False)

    # 5. 다운샘플
    raw.resample(p["sfreq"])
    sf = raw.info["sfreq"]

    # 6~7. 저장 (µV 단위, float32)
    data = (raw.get_data() * 1e6).astype(np.float32)
    seg_start = np.array([int(round(s * sf)) for s, _, _ in segs])
    seg_end = np.array([min(int(round(e * sf)), data.shape[1]) for _, e, _ in segs])
    out_root.mkdir(parents=True, exist_ok=True)
    np.savez(out, data=data, sfreq=sf, ch_names=np.array(raw.ch_names),
             seg_start=seg_start, seg_end=seg_end,
             seg_cond=np.array([c for _, _, c in segs]), bads=np.array(bads))
    total = (seg_end - seg_start).sum() / sf
    return f"{sub} OK  채널 {data.shape[0]}, 구간 {len(segs)}개, 사용 {total:.0f}초, 불량 채널 {len(bads)}개"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--index", type=int, help="이 번호 파일 하나만 처리 (0부터)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    sets = find_sets(cfg["paths"]["bids_root"], cfg["download"]["task"])
    out_root = Path(cfg["paths"]["prep_root"])
    if args.index is not None:
        sets = [sets[args.index]]
    print(f"처리할 파일 {len(sets)}개")
    log = []
    for s in sets:
        try:
            msg = preprocess_one(s, cfg, out_root)
        except Exception as e:
            msg = f"{s.name} 실패: {e}"
        print(msg)
        log.append(msg)
    if args.index is None:
        (out_root / "preprocess_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

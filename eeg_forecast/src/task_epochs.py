"""HBN 과제 EEG(surroundSupp 등) → 자극 시작점 기준 에포크. 사람당 .npz 1개.

왜 preprocess.py와 따로인가: 휴지기는 긴 구간을 통째로 저장하지만, 과제 EEG는
"자극 시작 직후 300 ms"만 필요하다. 그래서 같은 필터·불량 채널·평균 기준·250Hz를 거친 뒤
자극 시작 시각 주변만 잘라 저장한다. 원본 .set은 에포크 추출 후 지워도 된다.

순서
  1. 읽기 + 전극 위치(GSN-HydroCel-129)
  2. 1–45Hz 대역통과 + 60Hz 노치     (preprocess.py와 동일)
  3. 불량 채널 보간                    (preprocess.find_bad_channels 재사용)
  4. 평균 기준
  5. 250Hz 다운샘플
  6. events.tsv에서 자극 시작 행 고르기 → [tmin, tmax) 구간 잘라내기
  7. 저장: epochs (n, 채널, 시간) µV float32, 이벤트 정보, 통계

처음 쓸 때 (이벤트 이름 확인):
    python -m src.task_epochs --config configs/task.yaml --list-events      # 한 사람 events.tsv의 value 종류와 개수만 출력
전체:
    python -m src.task_epochs --config configs/task.yaml                     # config의 event_values 기준으로 추출
    python -m src.task_epochs --config configs/task.yaml --index 3           # 3번째 사람만 (Job 분할용)

저장 단위는 µV(원시 스케일)다. z-score는 평가 코드에서 한다 — 휴지기 모델과 같은
사람·채널별 통계를 쓸지, 에포크 자체 기준으로 할지는 평가 설정이지 데이터가 아니므로.
참고용으로 run 전체의 채널별 평균·표준편차(ch_mean, ch_std)는 같이 저장한다.
"""
import argparse
import csv
import json
from pathlib import Path

import mne
import numpy as np

from src.config import load_config
from src.preprocess import find_bad_channels

mne.set_log_level("WARNING")


def read_events(events_tsv, column="value"):
    """events.tsv → [(onset_sec, value_str)] 정렬. column = 이벤트 이름이 든 열."""
    with open(events_tsv) as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    ev = []
    for r in rows:
        try:
            ev.append((float(r["onset"]), r.get(column, "")))
        except (ValueError, TypeError):
            continue   # onset이 n/a인 행
    ev.sort()
    return ev


def find_task_files(bids_root, task, runs):
    """사람별 과제 .set 목록: {sub: [(run, set_path), ...]}."""
    out = {}
    for run in (runs or [None]):
        tag = f"_run-{run}" if run is not None else ""
        for p in sorted(Path(bids_root).glob(f"ds*/sub-*/eeg/sub-*_task-{task}{tag}_eeg.set")):
            sub = p.name.split("_")[0]
            out.setdefault(sub, []).append((run, p))
    return out


def clean_raw(raw, p):
    """preprocess.py 2~5단계와 같은 처리. (raw는 preload 상태여야 함)

    filter_phase (config preprocess.filter_phase 또는 --phase):
      zero    : 기본. 앞뒤 값을 같이 쓰는 필터(시점이 안 밀림). 분석용 관례지만,
                예측 과제에서는 입력 구간에 그 뒤(정답 구간)의 값이 조금 섞인다.
      minimum : zero와 같은 종류(FIR), 같은 통과 대역인데 과거 값만 쓰도록 바꾼 것(최소 위상).
                "섞는 방향"만 다르므로 zero와 직접 비교하기에 가장 공정하다.
      forward : 과거 값만 쓰는 다른 종류의 필터(IIR Butterworth 4차). 종류까지 달라 비교가 덜 깨끗하다.
      minimum·forward는 다운샘플도 필터 없이 건너뛰기(2칸마다 1칸)로 한다.
    반환: raw, 불량 채널, dec(데이터를 꺼낸 뒤 dec칸마다 1칸만 쓰면 목표 sfreq)
    """
    phase = p.get("filter_phase", "zero")
    raw.set_montage(mne.channels.make_standard_montage("GSN-HydroCel-129"), on_missing="warn")
    notch = p.get("notch") if p.get("notch") and p["notch"] < raw.info["sfreq"] / 2 else None
    if phase == "zero":
        raw.filter(p["l_freq"], p["h_freq"], picks="eeg")
        if notch:
            raw.notch_filter(notch, picks="eeg")
    elif phase == "minimum":
        raw.filter(p["l_freq"], p["h_freq"], picks="eeg", phase="minimum")
        if notch:
            raw.notch_filter(notch, picks="eeg", phase="minimum")
    elif phase == "forward":
        ip = dict(order=4, ftype="butter", output="sos")
        raw.filter(p["l_freq"], p["h_freq"], picks="eeg", method="iir", phase="forward", iir_params=ip)
        if notch:
            raw.notch_filter(notch, picks="eeg", method="iir", phase="forward",
                             iir_params=dict(order=2, ftype="butter", output="sos"), notch_widths=2.0)
    else:
        raise ValueError(f"filter_phase는 zero, minimum, forward 중 하나: {phase}")
    bads = find_bad_channels(raw, p["bad_channel_z"])
    raw.info["bads"] = bads
    if bads:
        raw.interpolate_bads(reset_bads=True)
    if p["reference"] == "average":
        raw.set_eeg_reference("average", projection=False)
    dec = 1
    if phase == "zero":
        raw.resample(p["sfreq"])
    else:
        ratio = raw.info["sfreq"] / p["sfreq"]
        if abs(ratio - round(ratio)) > 1e-6:
            raise ValueError(f"{phase} 모드는 정수배 다운샘플만 지원 ({raw.info['sfreq']} → {p['sfreq']})")
        dec = int(round(ratio))
    return raw, bads, dec


def cut_epochs(data, sf, onsets_sec, tmin, tmax):
    """data (채널, 시간), onsets_sec 리스트 → (n, 채널, T). 경계 밖 이벤트는 버림."""
    a, b = int(round(tmin * sf)), int(round(tmax * sf))
    T = b - a
    eps, kept = [], []
    for t in onsets_sec:
        s = int(round(t * sf)) + a
        if s < 0 or s + T > data.shape[1]:
            continue
        eps.append(data[:, s:s + T])
        kept.append(t)
    if not eps:
        return np.zeros((0, data.shape[0], T), np.float32), []
    return np.stack(eps).astype(np.float32), kept


def process_subject(sub, files, cfg, out_root: Path):
    p, t = cfg["preprocess"], cfg["task_epochs"]
    out = out_root / f"{sub}.npz"
    if out.exists():
        return f"{sub} skip (이미 있음)"
    wanted = set(t["event_values"])

    all_eps, all_onset, all_run, all_val = [], [], [], []
    bads_n, ch_names, stats = [], None, []
    for run, set_path in files:
        events_tsv = Path(str(set_path).replace("_eeg.set", "_events.tsv"))
        ev = [(o, v) for o, v in read_events(events_tsv, t.get("event_column", "value")) if v in wanted]
        if not ev:
            continue
        raw = mne.io.read_raw_eeglab(set_path, preload=True)
        if len(raw.ch_names) != 129:
            return f"{sub} 채널 {len(raw.ch_names)}개 (129개 기준 미달) → 제외"
        # 필요한 시간대만 (앞뒤 여유 2초: 필터 가장자리)
        t0 = max(0.0, ev[0][0] + t["tmin"] - 2.0)
        t1 = min(raw.times[-1], ev[-1][0] + t["tmax"] + 2.0)
        raw.crop(t0, t1)
        raw, bads, dec = clean_raw(raw, p)
        sf = raw.info["sfreq"] / dec
        data = (raw.get_data()[:, ::dec] * 1e6).astype(np.float32)
        eps, kept = cut_epochs(data, sf, [o - t0 for o, _ in ev], t["tmin"], t["tmax"])
        vals = [v for (o, v) in ev if (o - t0) in kept]
        all_eps.append(eps)
        all_onset += [o for o in kept]          # crop 이후 기준 초 (run 안에서의 상대 시각)
        all_run += [run if run is not None else 0] * len(kept)
        all_val += vals
        bads_n.append(len(bads))
        ch_names = raw.ch_names
        stats.append((data.mean(axis=1), data.std(axis=1)))

    if not all_eps or sum(len(e) for e in all_eps) == 0:
        return f"{sub} 이벤트 없음 → 제외"
    epochs = np.concatenate(all_eps)
    ch_mean = np.mean([m for m, _ in stats], axis=0)
    ch_std = np.mean([s for _, s in stats], axis=0)
    out_root.mkdir(parents=True, exist_ok=True)
    np.savez(out, epochs=epochs, sfreq=np.float64(cfg["preprocess"]["sfreq"]),
             ch_names=np.array(ch_names), tmin=np.float64(t["tmin"]), tmax=np.float64(t["tmax"]),
             onset_sec=np.array(all_onset), run=np.array(all_run), event_value=np.array(all_val),
             bads_n=np.int64(max(bads_n)), ch_mean=ch_mean.astype(np.float32), ch_std=ch_std.astype(np.float32))
    return f"{sub} OK  에포크 {len(epochs)}개 × {epochs.shape[1]}ch × {epochs.shape[2]}샘플, run {len(files)}개, 불량 채널 최대 {max(bads_n)}개"


def list_events(files, column):
    """이벤트 이름 확인용: 첫 사람 events.tsv의 value별 개수."""
    from collections import Counter
    for run, set_path in files:
        events_tsv = Path(str(set_path).replace("_eeg.set", "_events.tsv"))
        c = Counter(v for _, v in read_events(events_tsv, column))
        print(f"{set_path.name} (run {run}):")
        for v, n in c.most_common():
            print(f"   {n:5d}  {v}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/task.yaml")
    ap.add_argument("--index", type=int, help="이 번호 사람 하나만 (0부터)")
    ap.add_argument("--list-events", action="store_true", help="첫 사람의 이벤트 이름·개수만 출력하고 끝")
    ap.add_argument("--phase", choices=["zero", "minimum", "forward"], help="필터 방식 덮어쓰기 (clean_raw 설명 참고)")
    ap.add_argument("--l-freq", type=float, help="고역통과 경계(Hz) 덮어쓰기. 예: 0.1")
    ap.add_argument("--bad-z", type=float, help="불량 전극 판정 기준 덮어쓰기 (기본 5). 낮을수록 더 많이 불량 처리")
    ap.add_argument("--out", help="저장 폴더 덮어쓰기 (전처리 비교 실험용)")
    ap.add_argument("--limit", type=int, help="앞 N명만")
    ap.add_argument("--shard", help="i/n: 사람 목록을 n등분해 i번째만 처리 (0부터). Job 여러 개로 나눠 돌릴 때. 예: 0/2, 1/2")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.phase:
        cfg["preprocess"]["filter_phase"] = args.phase
    if args.l_freq is not None:
        cfg["preprocess"]["l_freq"] = args.l_freq
    if args.bad_z is not None:
        cfg["preprocess"]["bad_channel_z"] = args.bad_z
    if args.out:
        cfg["paths"]["task_epochs_root"] = args.out
    d, t = cfg["download"], cfg["task_epochs"]
    subjects = find_task_files(cfg["paths"]["bids_root"], d["task"], d.get("runs"))
    subs = sorted(subjects)
    print(f"과제 {d['task']} 파일 있는 사람 {len(subs)}명")
    if not subs:
        return
    if args.list_events:
        list_events(subjects[subs[0]], t.get("event_column", "value"))
        return
    if args.index is not None:
        subs = [subs[args.index]]
    if args.limit:
        subs = subs[: args.limit]
    if args.shard:
        i, n = (int(v) for v in args.shard.split("/"))
        subs = subs[i::n]
        print(f"나눠 돌리기 {i}/{n}: 이 Job은 {len(subs)}명")
    pp = cfg["preprocess"]
    print(f"필터 {pp['l_freq']}–{pp['h_freq']}Hz, 방식 {pp.get('filter_phase', 'zero')}, 불량 전극 기준 {pp['bad_channel_z']}, 저장 {cfg['paths']['task_epochs_root']}")
    out_root = Path(cfg["paths"]["task_epochs_root"])
    log = []
    for sub in subs:
        try:
            msg = process_subject(sub, subjects[sub], cfg, out_root)
        except Exception as e:
            msg = f"{sub} 실패: {e}"
        print(msg, flush=True)
        log.append(msg)
    if args.index is None:
        (out_root / ("task_epochs_log" + (("_" + args.shard.replace("/", "of")) if args.shard else "") + ".json")).write_text(json.dumps(log, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

"""전처리 결과(npz)를 학습용 경량 형식(npy + meta)으로 변환.

왜 필요한가: 1,691명을 전부 메모리(24GB)에 올릴 수 없어서,
학습 때 디스크에서 필요한 조각만 읽는 '지연 로딩'을 쓴다. 그걸 위해
  - {sub}.npy       : z-score까지 끝낸 신호, float16, 모양 (시간, 채널) — 디스크에서 조각 읽기용
  - {sub}.meta.npz  : 구간 정보, 불량 채널 수, 잡음 시점 누적합(창 거르기용) — 작아서 메모리에 올림
로 바꿔 둔다. 변환 후에는 원본 npz 없이 학습 가능.

사용:
    python scripts/convert_prep.py --config configs/default.yaml \
        --subjects-file data_lists/cohort_full_1691.csv
(이미 변환된 사람은 건너뜀)
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config  # noqa: E402


def convert_one(npz_path: Path, out_root: Path, reject_z: float):
    sub = npz_path.stem
    npy, meta = out_root / f"{sub}.npy", out_root / f"{sub}.meta.npz"
    if npy.exists() and meta.exists():
        return "skip"
    d = np.load(npz_path)
    x = d["data"].astype(np.float32)                      # (채널, 시간), µV
    seg_start, seg_end = d["seg_start"], d["seg_end"]

    # 사람·채널별 z-score (기존 EEGWindows와 동일한 방식: 사용 구간 기준 통계)
    used = np.concatenate([x[:, s:e] for s, e in zip(seg_start, seg_end)], axis=1)
    mu = used.mean(axis=1, keepdims=True)
    sd = used.std(axis=1, keepdims=True) + 1e-6
    z = ((x - mu) / sd).T                                  # (시간, 채널)

    # 창 거르기용: 시점별로 |z|>reject_z인 채널이 하나라도 있으면 1, 그 누적합
    viol = (np.abs(z) > reject_z).any(axis=1).astype(np.int32)
    bad_cum = np.concatenate([[0], np.cumsum(viol)]).astype(np.int64)

    out_root.mkdir(parents=True, exist_ok=True)
    tmp = out_root / f"{sub}.npy.part"
    with open(tmp, "wb") as f:          # np.save가 이름에 .npy를 덧붙이지 않게 파일로 저장
        np.save(f, z.astype(np.float16))
    tmp.rename(npy)
    np.savez(meta, sfreq=d["sfreq"], ch_names=d["ch_names"],
             seg_start=seg_start, seg_end=seg_end, seg_cond=d["seg_cond"],
             bads_n=np.int64(len(d["bads"])), bad_cum=bad_cum)
    return "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--subjects-file", help="participant_id 열이 있는 CSV. 주면 이 목록만 변환")
    args = ap.parse_args()
    cfg = load_config(args.config)
    prep = Path(cfg["paths"]["prep_root"])
    out = Path(cfg["paths"].get("prep_npy", "data/prep_npy"))
    reject_z = cfg["windows"]["reject_z"]

    files = sorted(prep.glob("sub-*.npz"))
    files = [f for f in files if f.name != "preprocess_log.json"]
    if args.subjects_file:
        with open(args.subjects_file, newline="") as f:
            wanted = {("sub-" + r["participant_id"]).replace("sub-sub-", "sub-")
                      for r in csv.DictReader(f)}
        files = [f for f in files if f.stem in wanted]

    done = skip = fail = 0
    for f in files:
        try:
            r = convert_one(f, out, reject_z)
            if r == "skip":
                skip += 1
            else:
                done += 1
        except Exception as e:
            print(f"{f.stem} 변환 실패: {e}", flush=True)
            fail += 1
    print(f"변환 {done}명, 건너뜀 {skip}명, 실패 {fail}명 → {out}", flush=True)


if __name__ == "__main__":
    main()

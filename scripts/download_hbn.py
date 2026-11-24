"""HBN-EEG 다운로드 (여러 명 동시에). RestingState 외 과제(surroundSupp 등)도 같은 스크립트.

- 메타데이터(participants.tsv, events/channels/json)는 OpenNeuro의 GitHub 미러에서
- 신호 파일(.set)은 OpenNeuro 공개 S3 버킷에서 (AWS 계정 필요 없음)

사용:
    python scripts/download_hbn.py --config configs/default.yaml --release R1 --max-subjects 20
    python scripts/download_hbn.py --ids data_lists/cohort_tune_300.csv --workers 6   # ID 목록으로 받기
    python scripts/download_hbn.py --config configs/task.yaml --ids data_lists/test_248.csv   # 과제 EEG (run 여러 개)

과제에 run이 여러 개면 config의 download.runs: [1, 2] 처럼 적는다 (파일명 _run-1_eeg.set).
runs가 없거나 null이면 RestingState처럼 run 없는 파일명.
중간에 끊겨도 같은 명령을 다시 치면 다 받은 사람은 건너뜀.
"""
import argparse
import csv
import io
import os
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config  # noqa: E402

RELEASES = {
    "R1": "ds005505", "R2": "ds005506", "R3": "ds005507", "R4": "ds005508",
    "R5": "ds005509", "R6": "ds005510", "R7": "ds005511", "R8": "ds005512",
    "R9": "ds005514", "R10": "ds005515", "R11": "ds005516",
}
GITHUB_RAW = os.environ.get("HBN_META_URL", "https://raw.githubusercontent.com/OpenNeuroDatasets/{ds}/main/{path}")
S3 = os.environ.get("HBN_DATA_URL", "https://s3.amazonaws.com/openneuro.org/{ds}/{path}")

lock = threading.Lock()
downloaded = [0]  # 전체 받은 바이트 (진행률 표시용)


def fetch_text(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read().decode("utf-8")


def remote_size(url):
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers.get("Content-Length", -1))


def download(url, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    size = remote_size(url)
    if dest.exists() and dest.stat().st_size == size:
        return 0
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
            with lock:
                downloaded[0] += len(chunk)
    tmp.rename(dest)
    return size


def one_subject(root, ds, sub, task, runs=None):
    """한 사람의 과제 파일 받기. runs=[1,2]면 _run-1, _run-2 각각. 합계 바이트와 걸린 시간 반환."""
    t0 = time.time()
    total = 0
    for run in (runs or [None]):
        base = f"{sub}/eeg/{sub}_task-{task}" + (f"_run-{run}" if run is not None else "")
        for suffix in ["_events.tsv", "_channels.tsv", "_eeg.json"]:
            p = root / f"{base}{suffix}"
            if p.exists():
                continue
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(fetch_text(GITHUB_RAW.format(ds=ds, path=base + suffix)))
        total += download(S3.format(ds=ds, path=base + "_eeg.set"), root / f"{base}_eeg.set")
    return total, time.time() - t0


def progress(stop, t_start):
    """30초마다 전체 진행 상황 출력."""
    while not stop.wait(30):
        mb = downloaded[0] / 1e6
        print(f"  ... 지금까지 {mb:.0f}MB 받음, 평균 {mb / (time.time() - t_start):.1f}MB/s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--release")
    ap.add_argument("--max-subjects", type=int)
    ap.add_argument("--workers", type=int, default=6, help="동시에 받을 사람 수")
    ap.add_argument("--ids", help="participant_id,release 두 열짜리 CSV. 주면 이 목록만 받음")
    args = ap.parse_args()

    cfg = load_config(args.config)
    task = cfg["download"]["task"]
    runs = cfg["download"].get("runs") or None
    bids = Path(cfg["paths"]["bids_root"])

    # 받을 (사람, 데이터셋) 목록 만들기
    if args.ids:  # ID 목록 모드: participant_id,release CSV
        with open(args.ids, newline="") as f:
            rows = [r for r in csv.DictReader(f)]
        jobs = []
        for r in rows:
            sub = r["participant_id"]
            jobs.append((("sub-" + sub) if not sub.startswith("sub-") else sub, RELEASES[r["release"]]))
        if args.max_subjects:
            jobs = jobs[: args.max_subjects]
        per_ds = {}
        for _, ds in jobs:
            per_ds[ds] = per_ds.get(ds, 0) + 1
        print(f"ID 목록 {args.ids}: {len(jobs)}명, 릴리스별 {per_ds}", flush=True)
    else:          # 릴리스 모드: 그 릴리스에서 과제가 available인 사람
        release = args.release or cfg["download"]["release"]
        max_n = args.max_subjects if args.max_subjects is not None else cfg["download"]["max_subjects"]
        ds = RELEASES[release]
        root = bids / ds
        tsv = fetch_text(GITHUB_RAW.format(ds=ds, path="participants.tsv"))
        root.mkdir(parents=True, exist_ok=True)
        (root / "participants.tsv").write_text(tsv)
        rows = list(csv.DictReader(io.StringIO(tsv), delimiter="\t"))
        subs = [r["participant_id"] for r in rows if r.get(task) == "available"]
        print(f"{release} ({ds}): {task} available {len(subs)}명 / 전체 {len(rows)}명", flush=True)
        if max_n:
            subs = subs[:max_n]
        jobs = [(s, ds) for s in subs]
    print(f"과제 {task}" + (f" run {runs}" if runs else "") +
          f": {len(jobs)}명을 동시에 {args.workers}명씩 받습니다. (30초마다 진행 상황 표시)", flush=True)

    # 2) 사람별 파일 (여러 명 동시에)
    t_start = time.time()
    stop = threading.Event()
    threading.Thread(target=progress, args=(stop, t_start), daemon=True).start()
    ok, fail, done = 0, [], 0
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(one_subject, bids / d, d, s, task, runs): s for s, d in jobs}
        for fut in as_completed(futs):
            sub = futs[fut]
            done += 1
            try:
                n, sec = fut.result()
                msg = "이미 있음 (건너뜀)" if n == 0 else f"{n / 1e6:.0f}MB, {sec:.0f}초"
                print(f"[{done}/{len(jobs)}] {sub} {msg}", flush=True)
                ok += 1
            except Exception as e:  # 한 명 실패해도 계속
                print(f"[{done}/{len(jobs)}] {sub} 실패: {e}", flush=True)
                fail.append(sub)
    stop.set()
    mins = (time.time() - t_start) / 60
    print(f"완료 {ok}명, 실패 {len(fail)}명 {fail if fail else ''}  (총 {mins:.1f}분)")
    if fail:
        print("실패한 사람은 같은 명령을 다시 치면 다시 시도해요.")


if __name__ == "__main__":
    main()

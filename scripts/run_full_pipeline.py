"""전체 코호트 자동 파이프라인: 배치 단위로 다운로드 → 전처리 Job → 변환 → 원본 삭제.

저장 공간(원본 전체 ~175GB > 한도) 때문에 한 번에 받지 않고,
배치(기본 100명)씩 받아서 전처리·변환이 끝나면 그 배치의 원본(.set)과
중간 파일(npz)을 지워 공간을 회수한다. 최종 산출물은 사람당
{sub}.npy(float16) + {sub}.meta.npz 뿐이라 1,691명 ≈ 31GB.

중단돼도 같은 명령으로 다시 실행하면 끝난 사람은 건너뛰고 이어서 한다.
다음 배치 다운로드를 전처리 Job과 동시에 진행해서 시간을 아낀다.

사용 (서버 접속 노드에서, nohup 권장):
    nohup python scripts/run_full_pipeline.py \
        --ids data_lists/cohort_full_1691.csv --then-train > pipeline.log 2>&1 &
로컬 테스트:
    python scripts/run_full_pipeline.py --ids ... --runner local
"""
import argparse
import csv
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config  # noqa: E402

RELEASES = {
    "R1": "ds005505", "R2": "ds005506", "R3": "ds005507", "R4": "ds005508",
    "R5": "ds005509", "R6": "ds005510", "R7": "ds005511", "R8": "ds005512",
    "R9": "ds005514", "R10": "ds005515", "R11": "ds005516",
}
JOB_RES = ["-p", "4000ada", "-c", "3", "-m", "20G", "-G", "1", "-t", "0-02:00:00"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd, **kw):
    return subprocess.run(cmd, text=True, capture_output=True, **kw)


def read_ids(path):
    with open(path, newline="") as f:
        rows = [(r["participant_id"].strip(), r["release"].strip()) for r in csv.DictReader(f)]
    return [("sub-" + p if not p.startswith("sub-") else p, rel) for p, rel in rows]


def write_ids(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["participant_id", "release"])
        for sub, rel in rows:
            w.writerow([sub.replace("sub-", "", 1), rel])


def download(ids_file, workers, config):
    r = run([sys.executable, "scripts/download_hbn.py", "--config", config,
             "--ids", str(ids_file), "--workers", str(workers)])
    tail = "\n".join((r.stdout + r.stderr).splitlines()[-3:])
    log(f"다운로드 결과: {tail}")
    if r.returncode != 0:
        log("다운로드 명령이 실패했지만 계속 진행 (받은 사람만 처리됨)")


def run_prep_job(runner, ids_file, config):
    """전처리+변환을 Job으로 실행하고 끝날 때까지 대기. 성공 여부 반환."""
    cmd_tail = ["bash", "scripts/job_prep_convert.sh", str(ids_file), config]
    if runner == "local":
        r = subprocess.run(cmd_tail)
        return r.returncode == 0
    r = run(["jobsubmit", *JOB_RES, *cmd_tail])
    m = re.search(r"Submitted batch job (\d+)", r.stdout + r.stderr)
    if not m:
        log(f"Job 제출 실패:\n{r.stdout}\n{r.stderr}")
        return False
    job = m.group(1)
    log(f"전처리 Job {job} 제출, 완료 대기 중...")
    while True:
        time.sleep(30)
        q = run(["squeue", "-h", "-j", job])
        if not q.stdout.strip():
            break
    s = run(["sacct", "-X", "-n", "-j", job, "-o", "State"])
    state = s.stdout.strip().split()[0] if s.stdout.strip() else "UNKNOWN"
    log(f"Job {job} 종료 상태: {state}")
    if state not in ("COMPLETED", "UNKNOWN"):
        log(f"stderr 꼬리: " + "\n".join(
            Path.home().joinpath("jobs", job, "stderr.log").read_text(errors="ignore").splitlines()[-5:]))
    return state in ("COMPLETED", "UNKNOWN")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--config", default="configs/full.yaml")
    ap.add_argument("--batch-size", type=int, default=100)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--runner", choices=["jobsubmit", "local"], default="jobsubmit")
    ap.add_argument("--then-train", action="store_true", help="끝나면 none/learned 학습 Job 제출")
    ap.add_argument("--keep-raw", action="store_true", help="원본 .set을 지우지 않음 (테스트용)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    bids = Path(cfg["paths"]["bids_root"])
    prep = Path(cfg["paths"]["prep_root"])
    npy_root = Path(cfg["paths"]["prep_npy"])
    task = cfg["download"]["task"]
    tmp = Path("data_lists/_batches")
    tmp.mkdir(parents=True, exist_ok=True)

    all_ids = read_ids(args.ids)
    done = {p.name[:-len(".meta.npz")] for p in npy_root.glob("sub-*.meta.npz")} if npy_root.exists() else set()
    todo = [(s, r) for s, r in all_ids if s not in done]
    log(f"전체 {len(all_ids)}명 중 이미 완료 {len(all_ids) - len(todo)}명, 남음 {len(todo)}명")
    batches = [todo[i:i + args.batch_size] for i in range(0, len(todo), args.batch_size)]

    # 배치 0 다운로드를 먼저, 이후에는 Job 도는 동안 다음 배치를 받음
    if batches:
        f0 = tmp / "batch_000.csv"
        write_ids(f0, batches[0])
        log(f"배치 1/{len(batches)} 다운로드 시작 ({len(batches[0])}명)")
        download(f0, args.workers, args.config)

    for bi, batch in enumerate(batches):
        ids_file = tmp / f"batch_{bi:03d}.csv"
        if not ids_file.exists():
            write_ids(ids_file, batch)

        dl_thread = None
        if bi + 1 < len(batches):
            nxt = tmp / f"batch_{bi + 1:03d}.csv"
            write_ids(nxt, batches[bi + 1])
            log(f"배치 {bi + 2}/{len(batches)} 다운로드를 백그라운드로 시작")
            dl_thread = threading.Thread(target=download, args=(nxt, args.workers, args.config), daemon=True)
            dl_thread.start()

        log(f"배치 {bi + 1}/{len(batches)} 전처리+변환 시작 ({len(batch)}명)")
        ok = run_prep_job(args.runner, Path(args.ids), args.config)   # 변환은 전체 목록 기준 (밀린 사람도 처리)
        if not ok:
            log("이 배치 Job이 실패했지만 다음 배치로 계속 (재실행하면 다시 시도됨)")

        # 변환 완료된 사람의 원본(.set)과 중간(npz) 삭제 → 공간 회수 (전체 완료자 대상, 반복해도 안전)
        freed = 0
        for sub, rel in (all_ids if not args.keep_raw else []):
            if not (npy_root / f"{sub}.meta.npz").exists():
                continue
            for p in [bids / RELEASES[rel] / sub / "eeg" / f"{sub}_task-{task}_eeg.set",
                      prep / f"{sub}.npz"]:
                if p.exists():
                    freed += p.stat().st_size
                    p.unlink()
        if not args.keep_raw:
            log(f"배치 {bi + 1} 정리: {freed / 1e9:.1f}GB 회수")
        else:
            log(f"배치 {bi + 1} 정리 생략 (--keep-raw)")
        if dl_thread:
            dl_thread.join()

    n_done = len(list(npy_root.glob("sub-*.meta.npz")))
    log(f"파이프라인 끝. 변환 완료 {n_done}명 / 목표 {len(all_ids)}명")
    missing = [s for s, _ in all_ids if s not in
               {p.name[:-len('.meta.npz')] for p in npy_root.glob('sub-*.meta.npz')}]
    if missing:
        log(f"미완료 {len(missing)}명 (데이터 불량 또는 실패): {missing[:20]}{' ...' if len(missing) > 20 else ''}")

    if args.then_train and args.runner == "jobsubmit":
        for spatial in ["none", "learned"]:
            r = run(["jobsubmit", "-p", "4000ada", "-c", "3", "-m", "20G", "-G", "1",
                     "-t", "0-12:00:00", "bash", "scripts/job_train.sh", spatial,
                     "--config", args.config])
            log(f"학습 Job 제출({spatial}): " + (r.stdout + r.stderr).strip().splitlines()[0])


if __name__ == "__main__":
    main()

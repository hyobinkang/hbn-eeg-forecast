"""S3에서 404가 난 사람들을 OpenNeuro 공식 API로 받아보는 우회 스크립트.

ID 목록을 읽고, 아직 .set이 없고 변환(.meta.npz)도 안 된 사람만 골라서
  1) 메타데이터(events/channels/json)는 GitHub에서 (없을 때만)
  2) 신호(.set)는 openneuro.org의 스냅샷 파일 API에서
받는다.

사용:
    python scripts/download_missing_via_api.py --ids data_lists/cohort_tune_300.csv
"""
import argparse
import csv
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config  # noqa: E402

RELEASES = {
    "R1": "ds005505", "R2": "ds005506", "R3": "ds005507", "R4": "ds005508",
    "R5": "ds005509", "R6": "ds005510", "R7": "ds005511", "R8": "ds005512",
    "R9": "ds005514", "R10": "ds005515", "R11": "ds005516",
}
GITHUB_RAW = "https://raw.githubusercontent.com/OpenNeuroDatasets/{ds}/main/{path}"
GRAPHQL = "https://openneuro.org/crn/graphql"
SNAP_FILE = "https://openneuro.org/crn/datasets/{ds}/snapshots/{tag}/files/{fkey}"


def latest_snapshot(ds):
    q = json.dumps({"query": '{dataset(id:"%s"){latestSnapshot{tag}}}' % ds}).encode()
    req = urllib.request.Request(GRAPHQL, data=q, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        out = json.load(r)
    return out["data"]["dataset"]["latestSnapshot"]["tag"]


def fetch_to(url, dest: Path, binary=True):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=300) as r, open(tmp, "wb") as f:
        total = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            total += len(chunk)
    if binary and total < 1_000_000:   # .set이 1MB도 안 되면 에러 페이지일 가능성
        head = tmp.read_bytes()[:200]
        if b"<html" in head.lower() or b"error" in head.lower():
            tmp.unlink()
            raise RuntimeError(f"받은 내용이 데이터가 아님 ({total} bytes)")
    tmp.rename(dest)
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/full.yaml")
    ap.add_argument("--ids", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    bids = Path(cfg["paths"]["bids_root"])
    npy_root = Path(cfg["paths"].get("prep_npy", "data/prep_npy"))
    task = cfg["download"]["task"]

    with open(args.ids, newline="") as f:
        rows = list(csv.DictReader(f))
    missing = []
    for r in rows:
        sub = "sub-" + r["participant_id"] if not r["participant_id"].startswith("sub-") else r["participant_id"]
        ds = RELEASES[r["release"]]
        # 변환이 끝난 사람은 원본 .set을 지웠으므로 .meta.npz로 완료 여부를 판단 (재다운로드 사고 방지)
        if (npy_root / f"{sub}.meta.npz").exists():
            continue
        if not (bids / ds / sub / "eeg" / f"{sub}_task-{task}_eeg.set").exists():
            missing.append((sub, ds))
    print(f"아직 없는 사람 {len(missing)}명: {[s for s, _ in missing]}", flush=True)
    if not missing:
        return

    tags = {}
    ok, fail = 0, []
    for sub, ds in missing:
        base = f"{sub}/eeg/{sub}_task-{task}"
        try:
            if ds not in tags:
                tags[ds] = latest_snapshot(ds)
                print(f"{ds} 최신 스냅샷: {tags[ds]}", flush=True)
            for suffix in ["_events.tsv", "_channels.tsv", "_eeg.json"]:
                p = bids / ds / f"{base}{suffix}"
                if not p.exists():
                    fetch_to(GITHUB_RAW.format(ds=ds, path=base + suffix), p, binary=False)
            fkey = f"{sub}:eeg:{sub}_task-{task}_eeg.set"
            n = fetch_to(SNAP_FILE.format(ds=ds, tag=tags[ds], fkey=fkey), bids / ds / f"{base}_eeg.set")
            print(f"{sub} OK ({n / 1e6:.0f}MB)", flush=True)
            ok += 1
        except Exception as e:
            print(f"{sub} 실패: {e}", flush=True)
            fail.append(sub)
    print(f"완료 {ok}명, 실패 {len(fail)}명 {fail if fail else ''}")
    if fail:
        print("이 사람들은 OpenNeuro 웹사이트에서도 아직 못 받는 상태일 수 있어요. 빼고 진행해도 됩니다.")


if __name__ == "__main__":
    main()

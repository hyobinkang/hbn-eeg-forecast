"""splits.json의 한 분할(test 등)을 다운로드용 ID 목록(participant_id,release)으로.

사용:
    python scripts/make_ids_from_split.py --split test \
        --splits runs_full/splits.json --cohort data_lists/cohort_full_1691.csv \
        --out data_lists/test_248.csv
"""
import argparse
import csv
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--splits", default="runs_full/splits.json")
    ap.add_argument("--cohort", default="data_lists/cohort_full_1691.csv")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    subs = json.load(open(args.splits))[args.split]
    with open(args.cohort, newline="") as f:
        release = {("sub-" + r["participant_id"]).replace("sub-sub-", "sub-"): r["release"]
                   for r in csv.DictReader(f)}
    rows = [(s.replace("sub-", "", 1), release[s]) for s in subs if s in release]
    missing = [s for s in subs if s not in release]
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["participant_id", "release"])
        w.writerows(rows)
    print(f"{args.split} {len(subs)}명 → {args.out}에 {len(rows)}명 기록" +
          (f", 코호트에 없음 {len(missing)}명: {missing[:5]}" if missing else ""))


if __name__ == "__main__":
    main()

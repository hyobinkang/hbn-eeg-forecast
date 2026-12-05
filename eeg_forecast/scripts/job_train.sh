#!/bin/bash
# 학습 + test 평가
# 제출: jobsubmit -p 4000ada -c 3 -m 20G -G 1 -t 0-06:00:00 bash scripts/job_train.sh none
#       (none = EEG-only, learned = 대조군)
set -e
cd "$(dirname "$0")/.."
PYTHONUNBUFFERED=1 conda run -n eeg --no-capture-output python -m src.train --config configs/default.yaml --spatial "${1:-none}" "${@:2}"

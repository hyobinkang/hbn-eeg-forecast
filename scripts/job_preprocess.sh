#!/bin/bash
# 전처리 (CPU 작업). 20명 기준 30분 안쪽 예상
# 제출: jobsubmit -p 4000ada -c 3 -m 20G -G 1 -t 0-02:00:00 bash scripts/job_preprocess.sh
set -e
cd "$(dirname "$0")/.."
PYTHONUNBUFFERED=1 conda run -n eeg --no-capture-output python -m src.preprocess --config configs/default.yaml

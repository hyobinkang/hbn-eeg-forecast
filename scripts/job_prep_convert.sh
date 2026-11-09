#!/bin/bash
# 전처리 + 지연 로딩용 변환 (run_full_pipeline.py가 배치마다 제출)
# $1: 변환 대상 ID 목록 CSV, $2: 설정 파일 (기본 configs/full.yaml)
set -e
cd "$(dirname "$0")/.."
CFG="${2:-configs/full.yaml}"
if command -v conda >/dev/null 2>&1; then
  RUN="conda run -n eeg --no-capture-output python"
else
  RUN="python"
fi
PYTHONUNBUFFERED=1 $RUN -m src.preprocess --config "$CFG"
PYTHONUNBUFFERED=1 $RUN scripts/convert_prep.py --config "$CFG" ${1:+--subjects-file "$1"}

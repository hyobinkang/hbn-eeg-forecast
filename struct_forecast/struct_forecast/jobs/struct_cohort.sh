#!/bin/bash
# 모든 prior가 끝난 뒤 한 번 실행한다. QC, 분할, 템플릿, 편차, 보고서.
# 사용: bash struct_forecast/jobs/struct_cohort.sh cfg.json <팀 레포>/runs_full/splits.json [participants.csv]
set -euo pipefail
python -m struct_forecast.structure.build cohort --config "$1" --split "$2" ${3:+--participants "$3"}

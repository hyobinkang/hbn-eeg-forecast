#!/bin/bash
# 클러스터 코호트 단계
set -euo pipefail
python -m neuroweave.structure.build cohort --config "$1" --split "$2" ${3:+--participants "$3"}

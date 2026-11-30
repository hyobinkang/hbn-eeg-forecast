#!/bin/bash
# 평가 샤드 1개. 샤드가 모두 끝나면 summarize를 돌린다.
# 사용: bash struct_forecast/jobs/task_eval.sh <팀 레포> struct_out/manifest.csv <샤드 번호> <샤드 수> [추가 인자]
#   예: jobsubmit -p 4000ada -c 3 -m 20G -G 1 -t 0-12:00:00 bash struct_forecast/jobs/task_eval.sh ~/workspace/hbn-eeg-forecast struct_out/manifest.csv 0 4 \
#       --nn-run ~/workspace/hbn-eeg-forecast/runs_task/ar_residual-none
#   python -m struct_forecast.integration.summarize --out eval_task --participants participants.csv
set -euo pipefail
TEAM=$1; MAN=$2; SHARD=$3; N=$4; shift 4
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-3} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-3}
python -u -m struct_forecast.integration.run_task_eval --team-root "$TEAM" --manifest "$MAN" \
    --out "${OUT:-eval_task}" --shard "$SHARD" --n-shards "$N" "$@"

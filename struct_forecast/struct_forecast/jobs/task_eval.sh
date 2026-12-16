#!/bin/bash
# 클러스터 평가 샤드 실행
set -euo pipefail
TEAM=$1; MAN=$2; SHARD=$3; N=$4; shift 4
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-3} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-3}
python -u -m neuroweave.integration.run_task_eval --team-root "$TEAM" --manifest "$MAN" \
    --out "${OUT:-eval_task}" --shard "$SHARD" --n-shards "$N" "$@"

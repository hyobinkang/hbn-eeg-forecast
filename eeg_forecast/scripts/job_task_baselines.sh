#!/bin/bash
# 과제 기준선 Job. 사용: jobsubmit ... bash scripts/job_task_baselines.sh [추가 인자]
#   예) bash scripts/job_task_baselines.sh --limit 3
# - 스레드 수를 할당 CPU에 맞춤 (안 맞추면 BLAS가 노드 전체 코어만큼 스레드를 띄워 매우 느려짐)
# - --no-capture-output + python -u: 로그가 바로바로 stdout.log에 찍힘
N=${SLURM_CPUS_PER_TASK:-3}
export OMP_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N MKL_NUM_THREADS=$N NUMEXPR_NUM_THREADS=$N
cd ~/workspace/hbn-eeg-forecast/eeg_forecast
echo "threads=$N  $(date)"
conda run --no-capture-output -n eeg python -u -m src.task_baselines --config configs/task.yaml "$@"
echo "done $(date)"

#!/bin/bash
# 선형 비교 모델 (신경망과 같은 학습 문제·같은 채점). 사용: jobsubmit ... bash scripts/job_task_linear.sh [--cond eyes_open]
N=${SLURM_CPUS_PER_TASK:-3}
export OMP_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N MKL_NUM_THREADS=$N NUMEXPR_NUM_THREADS=$N
cd ~/workspace/hbn-eeg-forecast/eeg_forecast
conda run --no-capture-output -n eeg python -u -m src.task_linear --config configs/task.yaml "$@"
echo "done $(date)"

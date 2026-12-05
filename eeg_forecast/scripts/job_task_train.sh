#!/bin/bash
# 자극 직후 예측 신경망: 휴지기로 학습 → 과제 에포크(test)에서 채점
# 사용: jobsubmit -p 4000ada -c 3 -m 20G -G 1 -t 0-06:00:00 bash scripts/job_task_train.sh [추가 인자]
#   예) bash scripts/job_task_train.sh --max-subjects 30 --epochs 2 --test-limit 10 --name quick   # 빠른 확인
#       bash scripts/job_task_train.sh                                   # 본 실행 (ar_residual, spatial none)
#       bash scripts/job_task_train.sh --mode plain                      # 비교용: 40 ms만 보는 신경망
N=${SLURM_CPUS_PER_TASK:-3}
export OMP_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N MKL_NUM_THREADS=$N NUMEXPR_NUM_THREADS=$N
cd ~/workspace/hbn-eeg-forecast/eeg_forecast
echo "start $(date)"
conda run --no-capture-output -n eeg python -u -m src.task_train --config configs/task.yaml "$@"
echo "done $(date)"

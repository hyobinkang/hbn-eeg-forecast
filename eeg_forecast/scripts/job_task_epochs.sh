#!/bin/bash
# 과제 원본(.set) → 자극 시점 기준 에포크. 사용:
#   jobsubmit -p 4000ada -c 3 -m 20G -G 1 -t 0-05:00:00 bash scripts/job_task_epochs.sh --out data/task_epochs_train --shard 0/2
#   jobsubmit -p 4000ada -c 3 -m 20G -G 1 -t 0-05:00:00 bash scripts/job_task_epochs.sh --out data/task_epochs_train --shard 1/2
N=${SLURM_CPUS_PER_TASK:-3}
export OMP_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N MKL_NUM_THREADS=$N NUMEXPR_NUM_THREADS=$N
cd ~/workspace/hbn-eeg-forecast/eeg_forecast
echo "start $(date)"
conda run --no-capture-output -n eeg python -u -m src.task_epochs --config configs/task.yaml "$@"
echo "done $(date)"

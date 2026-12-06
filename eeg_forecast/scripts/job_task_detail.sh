#!/bin/bash
# 저장된 모델을 구간·전극별, 주파수별로 자세히 채점 (학습 없음). 사용:
#   jobsubmit -p 4000ada -c 3 -m 20G -G 1 -t 0-00:30:00 bash scripts/job_task_detail.sh --name ar-learned-task-ft --spatial learned
N=${SLURM_CPUS_PER_TASK:-3}
export OMP_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N MKL_NUM_THREADS=$N NUMEXPR_NUM_THREADS=$N
cd ~/workspace/hbn-eeg-forecast/eeg_forecast
echo "start $(date)"
conda run --no-capture-output -n eeg python -u -m src.task_eval_detail --config configs/task.yaml "$@"
echo "done $(date)"

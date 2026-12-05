#!/bin/bash
# 20 Hz 기기 잡음이 있는 기록을 제외하고 전체 결과를 다시 계산한다. (밤새 돌려 두는 용도, 3~4시간)
# 사용: jobsubmit -p 4000ada -c 3 -m 20G -G 1 -t 0-08:00:00 bash scripts/job_recompute.sh
#   1) 과제 에포크 점검 → data_lists/task_exclude.txt
#   2) 기준선, 선형 비교, 기존 신경망 채점을 제외 목록 적용해 다시
#   3) 휴지기 1,656명 점검 → data_lists/rest_exclude.txt
#   4) 잡음 있는 휴지기 기록을 뺀 학습 데이터로 두 신경망을 새로 학습 (…-clean 이름으로 저장, 기존 결과는 보존)
N=${SLURM_CPUS_PER_TASK:-3}
export OMP_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N MKL_NUM_THREADS=$N NUMEXPR_NUM_THREADS=$N
cd ~/workspace/hbn-eeg-forecast/eeg_forecast
PY="conda run --no-capture-output -n eeg python -u"
step() { echo; echo "##### $1 ($(date +%H:%M:%S))"; }
rm -f data_lists/rest_exclude.txt          # 2단계는 기존 학습 데이터(저장된 창 모음) 그대로 사용

step "1. 과제 에포크 20 Hz 점검"
$PY scripts/check_20hz.py --task
step "2a. 기준선"
$PY -m src.task_baselines --config configs/task.yaml | tail -14
step "2b. 선형 비교"
$PY -m src.task_linear --config configs/task.yaml | tail -7
step "2c. 기존 신경망(AR 위에 보정) 채점만 다시"
$PY -m src.task_train --config configs/task.yaml --eval-only | tail -7
$PY -m src.task_train --config configs/task.yaml --cond eyes_open --eval-only | tail -7
step "중간 요약 (여기까지가 '평가 대상 3명 제외' 결과)"
$PY scripts/dump_results.py

step "3. 휴지기 20 Hz 점검"
$PY scripts/check_20hz.py --rest
step "4a. 새 학습: AR 위에 보정"
$PY -m src.task_train --config configs/task.yaml --name ar_residual-none-clean | tail -22
step "4b. 새 학습: AR 없이 입력만"
$PY -m src.task_train --config configs/task.yaml --mode plain --name plain-none-clean | tail -22
step "최종 요약"
$PY scripts/dump_results.py
echo "done $(date)"

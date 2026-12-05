#!/bin/bash
# 전처리 비교 실험: 같은 사람들(data/bids_task에 받아 둔 원본)을 세 가지 방식으로 에포크 추출 → 기준선 점수 비교
#   a_zero_1hz     지금 방식 (앞뒤를 같이 쓰는 필터, 1–45 Hz)
#   b_forward_1hz  과거만 쓰는 필터 (정답이 입력에 섞이지 않음)
#   c_zero_01hz    고역통과 경계를 0.1 Hz로 (자극 반응 모양 보존)
# 사용: jobsubmit -p 4000ada -c 3 -m 20G -G 1 -t 0-02:00:00 bash scripts/job_filter_check.sh
N=${SLURM_CPUS_PER_TASK:-3}
export OMP_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N MKL_NUM_THREADS=$N NUMEXPR_NUM_THREADS=$N
cd ~/workspace/hbn-eeg-forecast/eeg_forecast
PY="conda run --no-capture-output -n eeg python -u"
run() {   # 이름, 필터 방식, 고역통과 경계
  echo "===== $1 : 에포크 추출 ($(date +%H:%M:%S))"
  $PY -m src.task_epochs --config configs/task.yaml --phase "$2" --l-freq "$3" --out "data/task_epochs_chk/$1" 2>/dev/null | tail -4
  echo "===== $1 : 기준선"
  $PY -m src.task_baselines --config configs/task.yaml --epochs-root "data/task_epochs_chk/$1" --out "runs_task/chk/$1" | tail -14
}
run a_zero_1hz zero 1.0
run b_forward_1hz forward 1.0
run c_zero_01hz zero 0.1
echo "===== 시점별 R² (자극 후 44, 48, 52, 56, 60, 80, 100, 140, 200, 300 ms)"
$PY - <<'PYEOF'
import json
idx = [0, 1, 2, 3, 4, 9, 14, 24, 39, 64]
for v in ("a_zero_1hz", "b_forward_1hz", "c_zero_01hz"):
    m = json.load(open(f"runs_task/chk/{v}/metrics.json"))["baselines"]
    for k in ("persistence", "erp_loo", "ar10_60s"):
        print(f"{v:14s} {k:12s}", [round(m[k]["r2_per_step_mean"][i], 3) for i in idx])
PYEOF
echo "done $(date)"

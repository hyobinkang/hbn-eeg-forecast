#!/bin/bash
# 실험 1 다시: 필터가 값을 섞는 "방향"만 바꿔서 비교 (필터 종류·통과 대역은 동일)
#   a_zero_1hz     지금 방식 (앞뒤를 같이 씀)          ← 이미 만들어져 있으면 건너뜀
#   d_minimum_1hz  같은 필터를 과거만 쓰도록 바꾼 것
# 사용: jobsubmit -p 4000ada -c 3 -m 20G -G 1 -t 0-01:00:00 bash scripts/job_filter_check2.sh
N=${SLURM_CPUS_PER_TASK:-3}
export OMP_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N MKL_NUM_THREADS=$N NUMEXPR_NUM_THREADS=$N
cd ~/workspace/hbn-eeg-forecast/eeg_forecast
PY="conda run --no-capture-output -n eeg python -u"
run() {
  echo "===== $1 : 에포크 추출 ($(date +%H:%M:%S))"
  $PY -m src.task_epochs --config configs/task.yaml --phase "$2" --l-freq "$3" --out "data/task_epochs_chk/$1" 2>/dev/null | tail -3
  echo "===== $1 : 기준선"
  $PY -m src.task_baselines --config configs/task.yaml --epochs-root "data/task_epochs_chk/$1" --out "runs_task/chk/$1" | tail -14
}
run a_zero_1hz zero 1.0
run d_minimum_1hz minimum 1.0
echo "===== 시점별 R² (자극 후 44, 48, 52, 56, 60, 80, 100, 140, 200, 300 ms)"
$PY - <<'PYEOF'
import json
idx = [0, 1, 2, 3, 4, 9, 14, 24, 39, 64]
for v in ("a_zero_1hz", "d_minimum_1hz"):
    m = json.load(open(f"runs_task/chk/{v}/metrics.json"))["baselines"]
    for k in ("persistence", "erp_loo", "ar10_60s"):
        print(f"{v:14s} {k:12s}", [round(m[k]["r2_per_step_mean"][i], 3) for i in idx])
PYEOF
echo "done $(date)"

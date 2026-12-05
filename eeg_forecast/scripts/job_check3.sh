#!/bin/bash
# 전처리 점검 3번(크기 맞추기)·5번(기준값) — 한 번에 한 가지씩만 바꿔서 비교. VAR은 생략(결론이 이미 남).
#   A. 잡음 에포크 제외 기준 (181명, 원본 불필요): 6 / 8(지금) / 10 / 끄기
#   B. 크기 맞추기 방식   (181명, 원본 불필요): 전극마다 따로(지금) / 사람당 숫자 하나
#   C. 불량 전극 판정 기준 (20명, 받아 둔 원본): 3 / 5(지금) / 8
# 사용: jobsubmit -p 4000ada -c 3 -m 20G -G 1 -t 0-02:00:00 bash scripts/job_check3.sh
N=${SLURM_CPUS_PER_TASK:-3}
export OMP_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N MKL_NUM_THREADS=$N NUMEXPR_NUM_THREADS=$N
cd ~/workspace/hbn-eeg-forecast/eeg_forecast
PY="conda run --no-capture-output -n eeg python -u"
base() { echo "== $1 ($(date +%H:%M:%S))"; $PY -m src.task_baselines --config configs/task.yaml --no-var --out "runs_task/chk3/$1" "${@:2}" | tail -1; }

base A_reject6   --reject-z 6
base A_reject8   --reject-z 8
base A_reject10  --reject-z 10
base A_rejectoff --reject-z 0
base B_norm_subject --norm subject
for z in 3 8; do
  echo "== 에포크 추출: 불량 전극 기준 $z ($(date +%H:%M:%S))"
  $PY -m src.task_epochs --config configs/task.yaml --bad-z $z --out "data/task_epochs_chk/e_badz$z" 2>/dev/null | tail -2
done
base C_badz3 --epochs-root data/task_epochs_chk/e_badz3
base C_badz5 --epochs-root data/task_epochs_chk/a_zero_1hz
base C_badz8 --epochs-root data/task_epochs_chk/e_badz8

echo; echo "===== 요약 (R² 평균)"
$PY - <<'PYEOF'
import json
rows = [("A 제외 기준 6", "A_reject6"), ("A 제외 기준 8 (지금)", "A_reject8"), ("A 제외 기준 10", "A_reject10"),
        ("A 제외 안 함", "A_rejectoff"), ("B 전극마다 따로 (지금)", "A_reject8"), ("B 사람당 숫자 하나", "B_norm_subject"),
        ("C 불량 기준 3", "C_badz3"), ("C 불량 기준 5 (지금)", "C_badz5"), ("C 불량 기준 8", "C_badz8")]
print(f"{'':24s}{'사람':>5}{'제외 에포크':>14}{'직전값':>9}{'ERP':>8}{'AR10초':>9}{'AR60초':>9}")
for label, d in rows:
    m = json.load(open(f"runs_task/chk3/{d}/metrics.json")); b = m["baselines"]
    tot = m["n_rejected_total"] + m["n_epochs_total"]
    print(f"{label:24s}{m['n_subjects']:>5}{m['n_rejected_total']:>8}/{tot:<6}"
          f"{b['persistence']['r2_mean']:>9.3f}{b['erp_loo']['r2_mean']:>8.3f}"
          f"{b['ar10_10s']['r2_mean']:>9.3f}{b['ar10_60s']['r2_mean']:>9.3f}")
PYEOF
echo "done $(date)"

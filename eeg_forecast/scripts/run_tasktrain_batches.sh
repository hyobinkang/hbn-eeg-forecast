#!/bin/bash
# 학습·검증용 과제 기록을 묶음 단위로 처리: 받기 → 에포크 추출(Job 2개) → 원본 삭제 → 다음 묶음
# 주의: 할당량(quota -s)은 홈 전체 기준. 묶음 하나의 원본이 약 35 GB이므로 시작 전에 40 GB 이상 비어 있어야 함.
# 디스크 할당량 때문에 원본(.set, 한 사람 약 200 MB)을 한꺼번에 둘 수 없어서 이렇게 한다.
# 로그인 노드에서 실행 (다른 Job이 돌고 있지 않을 때):
#   nohup bash scripts/run_tasktrain_batches.sh > ~/tasktrain_batches.log 2>&1 &
# 묶음 명단: data_lists/tasktrain_batch_*.csv  (끝난 묶음은 .done 파일이 생겨 다시 실행해도 건너뜀)
cd ~/workspace/hbn-eeg-forecast/eeg_forecast || exit 1
eval "$(conda shell.bash hook)" && conda activate eeg
OUT=data/task_epochs_train
count() { ls $OUT/sub-*.npz 2>/dev/null | wc -l; }

for f in data_lists/tasktrain_batch_*.csv; do
  b=$(basename "$f" .csv)
  [ -f "data_lists/$b.done" ] && { echo "$b: 이미 끝남, 건너뜀"; continue; }
  echo "===== $b: 다운로드 시작 $(date '+%m-%d %H:%M')"
  python scripts/download_hbn.py --config configs/task.yaml --ids "$f" --workers 6 > ~/dl_$b.log 2>&1
  python scripts/download_hbn.py --config configs/task.yaml --ids "$f" --workers 6 >> ~/dl_$b.log 2>&1   # 일시 오류 재시도 (받은 사람은 건너뜀)
  n=$(find data/bids_task -name '*_eeg.set' 2>/dev/null | awk -F/ '{print $(NF-2)}' | sort -u | wc -l)
  before=$(count)
  echo "===== $b: 받은 사람 ${n}명 ($(du -sh data/bids_task | cut -f1)). 에포크 추출 Job 2개 제출 $(date '+%H:%M')"
  if [ "$n" -eq 0 ]; then echo "받은 사람이 없음. 멈춤."; exit 1; fi
  jobsubmit -p 4000ada -c 3 -m 20G -G 1 -t 0-03:00:00 bash scripts/job_task_epochs.sh --out $OUT --shard 0/2
  jobsubmit -p 4000ada -c 3 -m 20G -G 1 -t 0-03:00:00 bash scripts/job_task_epochs.sh --out $OUT --shard 1/2
  sleep 60
  while [ "$(squeue -u "$USER" -h | wc -l)" -gt 0 ]; do sleep 60; done
  after=$(count)
  new=$((after - before))
  echo "===== $b: 에포크 파일 ${new}개 추가 (전체 ${after}개) $(date '+%H:%M')"
  if [ $((new * 10)) -lt $((n * 8)) ]; then
    echo "받은 사람(${n})에 비해 만들어진 에포크(${new})가 너무 적음. 원본을 지우지 않고 멈춤. ~/jobs 의 마지막 두 Job 로그를 확인할 것."
    exit 1
  fi
  rm -rf data/bids_task/ds*
  touch "data_lists/$b.done"
done
echo "===== 전부 끝 $(date '+%m-%d %H:%M'). 에포크 파일 $(count)개"

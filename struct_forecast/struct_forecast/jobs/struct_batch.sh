#!/bin/bash
# 목록 파일의 START~END번째 피험자를 처리한다. 실패한 ID는 failed_<START>_<END>.txt에 적는다.
# 사용: bash struct_forecast/jobs/struct_batch.sh subjects.txt 1 20 cfg.json HBN_data/EEG_BIDS [trans]
LIST=$1; START=$2; END=$3; CFG=$4; EEG_BIDS=$5; TRANS_DIR=${6:-trans}
mkdir -p logs
sed -n "${START},${END}p" "$LIST" | while read -r SUB; do
  SUB=${SUB#sub-}; [ -z "$SUB" ] && continue
  bash "$(dirname "$0")/struct_one.sh" "$SUB" "$CFG" "$EEG_BIDS" "$TRANS_DIR" > "logs/struct_${SUB}.log" 2>&1 \
    || echo "$SUB" >> "failed_${START}_${END}.txt"
done

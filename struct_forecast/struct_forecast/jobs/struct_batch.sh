#!/bin/bash
# 클러스터 대상자별 구조 처리 배치
LIST=$1; START=$2; END=$3; CFG=$4; EEG_BIDS=$5; TRANS_DIR=${6:-trans}
mkdir -p logs
sed -n "${START},${END}p" "$LIST" | while read -r SUB; do
  SUB=${SUB#sub-}; [ -z "$SUB" ] && continue
  bash "$(dirname "$0")/struct_one.sh" "$SUB" "$CFG" "$EEG_BIDS" "$TRANS_DIR" > "logs/struct_${SUB}.log" 2>&1 \
    || echo "$SUB" >> "failed_${START}_${END}.txt"
done

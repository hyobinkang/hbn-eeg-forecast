#!/bin/bash
# 구조 파이프라인, 피험자 1명.
#   template 모드: bet, 5ttgen fsl, 템플릿 분할 정합, dwi, prior (템플릿 리드필드)
#   recon-all 모드: FreeSurfer, dwi, 헤드모델, prior (개인 리드필드)
# 사용: bash struct_forecast/jobs/struct_one.sh <ID> <cfg.json> <EEG_BIDS> [trans 폴더]
set -euo pipefail
SUB=$1; CFG=$2; EEG_BIDS=$3; TRANS_DIR=${4:-trans}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-8}}
cfg() { python -c "import json,sys;print(json.load(open(sys.argv[1])).get(sys.argv[2],''))" "$CFG" "$1"; }
MODE=$(cfg t1_tool)
SET=$(find -L "$EEG_BIDS" -name "sub-${SUB}_task-RestingState_eeg.set" | head -1)
[ -z "$SET" ] && { echo "sub-$SUB: 휴지기 .set 없음 ($EEG_BIDS)"; exit 1; }
echo "[$(date)] sub-$SUB 시작 (모드 $MODE)"
if [ "$MODE" = "template" ]; then
  TPL=$(cfg template_dir); [ -z "$TPL" ] && TPL="$(cfg work_dir)/template"
  python -m struct_forecast.structure.template_assets --out "$TPL" > /dev/null
  python -m struct_forecast.structure.build t1  --sub "$SUB" --config "$CFG"
  python -m struct_forecast.structure.build dwi --sub "$SUB" --config "$CFG"
  python -m struct_forecast.structure.build prior --sub "$SUB" --config "$CFG" --eeg-info "$SET"
else
  export SUBJECTS_DIR=$(cfg subjects_dir)
  python -m struct_forecast.structure.build t1  --sub "$SUB" --config "$CFG"
  python -m struct_forecast.structure.build dwi --sub "$SUB" --config "$CFG"
  python -m struct_forecast.structure.headmodel --sub "$SUB" --subjects-dir "$SUBJECTS_DIR" --eeg-info "$SET" --out-dir "$TRANS_DIR"
  python -m struct_forecast.structure.build prior --sub "$SUB" --config "$CFG" --eeg-info "$SET" \
      --trans "$TRANS_DIR/sub-${SUB}-trans.fif"
fi
echo "[$(date)] sub-$SUB 끝"

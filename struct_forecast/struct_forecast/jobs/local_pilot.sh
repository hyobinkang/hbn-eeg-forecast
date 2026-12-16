#!/bin/bash
# 로컬 파일럿 전체 실행 (선정, 구조, EEG, 코호트, 평가, 그림)
set -eo pipefail
HBN=$(realpath "$1"); TEAM=$(realpath "$2"); WORK=${3:-$HOME/nw_pilot}
STEPS=${STEPS:-"pick assets struct eeg cohort check eval viz"}
NW=$(cd "$(dirname "$0")/../.." && pwd)
export PYTHONPATH="$NW:$PYTHONPATH"
mkdir -p "$WORK/logs"
has() { [[ " $STEPS " == *" $1 "* ]]; }
say() { echo -e "\n===== [$(date +%H:%M)] $* ====="; }

say "0. 환경 점검"
for t in python mrconvert labelconvert 5ttgen dwifslpreproc tckgen bet fast run_first_all flirt eddy topup \
         N4BiasFieldCorrection antsRegistrationSyNQuick.sh antsApplyTransforms; do
  printf "  %-30s %s\n" "$t" "$(command -v $t || echo '없음 error')"
done
python -c "import numpy, scipy, pandas, matplotlib, yaml, mne, nibabel; print('  python 패키지 OK, mne', mne.__version__)"

if has pick; then
  say "1. 파일럿 피험자 선정 + 경로 연결 + cfg.json"
  python "$NW/neuroweave/tools/pick_pilot.py" --hbn "$HBN" --team "$TEAM" --work "$WORK"
fi
CFG="$WORK/cfg.json"
SPLITS="$TEAM/runs_full/splits.json"
if [ -f "$WORK/pilot_splits.json" ]; then
  SPLITS="$WORK/pilot_splits.json"; echo "  ! 파일럿 전용 분할 사용: $SPLITS (코드 확인용)"
fi
MODE=$(python -c "import json;print(json.load(open('$CFG'))['t1_tool'])")
if [ "$MODE" != "template" ]; then
  export SUBJECTS_DIR=$(python -c "import json;print(json.load(open('$CFG'))['subjects_dir'])"); mkdir -p "$SUBJECTS_DIR"
  [ -n "$FS_LICENSE" ] && [ -f "$FS_LICENSE" ] || echo "  [error] recon-all 모드인데 FS_LICENSE 없음"
fi

if has assets && [ "$MODE" = "template" ]; then
  say "1b. 템플릿 자원 (fsaverage 다운로드/변환, 템플릿 리드필드 1회 계산)"
  TPL="$WORK/work/template"
  python -m neuroweave.structure.template_assets --out "$TPL"
  FIRST=$(head -1 "$WORK/pilot_subjects.txt")
  SET=$(find -L "$HBN/EEG_BIDS" -name "sub-${FIRST}_task-RestingState_eeg.set" | head -1)
  python - "$SET" "$TPL" <<'PY'
import sys
from neuroweave.structure.leadfield import template_region_leadfield
from neuroweave.structure.template_assets import prepare
K, ch = template_region_leadfield(sys.argv[1], prepare(sys.argv[2]), sys.argv[2])
print(f"  템플릿 리드필드 {K.shape} (채널 {len(ch)}) 저장")
PY
fi

if has struct; then
  say "2. 구조: 피험자별 T1 -> dwi -> prior (모드 $MODE, 로그 $WORK/logs/)"
  PAR=${PARALLEL:-2}
  NT=$(( ( $(nproc) + PAR - 1 ) / PAR ))
  python - "$CFG" "$NT" <<'PY'
import json, sys; c = json.load(open(sys.argv[1])); c["nthreads"] = int(sys.argv[2]); json.dump(c, open(sys.argv[1], "w"), indent=1)
PY
  run_one() {
    SUB=$1
    if [ -f "$WORK/struct_out/priors/sub-${SUB}_prior.npz" ]; then echo "  sub-$SUB: 이미 있음"; return; fi
    echo "  sub-$SUB 시작 $(date +%H:%M)"
    ( cd "$WORK" && OMP_NUM_THREADS=$NT bash "$NW/neuroweave/jobs/struct_one.sh" "$SUB" "$CFG" "$HBN/EEG_BIDS" "$WORK/trans" ) \
      > "$WORK/logs/struct_${SUB}.log" 2>&1 && echo "  sub-$SUB 완료 $(date +%H:%M)" \
      || echo "  [error] sub-$SUB 실패 -> $WORK/logs/struct_${SUB}.log"
  }
  export -f run_one; export WORK NW CFG HBN NT
  grep -v '^$' "$WORK/pilot_subjects.txt" | xargs -P "$PAR" -I{} bash -c 'run_one {}'
fi

if has eeg; then
  say "3. 팀 EEG 전처리 (휴지기 -> prep_npy, 과제 -> task_epochs). 파일럿 피험자만 연결돼 있음"
  ( cd "$TEAM" && python -m src.preprocess --config configs/full.yaml \
      && python scripts/convert_prep.py --config configs/full.yaml \
      && python -m src.task_epochs --config configs/task.yaml ) 2>&1 | tee "$WORK/logs/team_eeg.log"
fi

if has cohort; then
  say "4. 구조 코호트: 팀 분할로 템플릿/편차/QC"
  ( cd "$WORK" && python -m neuroweave.structure.build cohort --config "$CFG" --split "$SPLITS" )
fi

if has check; then
  say "5. 입력 점검"
  python -m neuroweave.integration.check_inputs --team-root "$TEAM" --manifest "$WORK/struct_out/manifest.csv" --splits "$SPLITS"
fi

if has eval; then
  say "6. 통합 평가 + 요약"
  NN=""
  [ -n "$NN_RUN" ] && NN="--nn-run $NN_RUN"
  python -m neuroweave.integration.run_task_eval --team-root "$TEAM" --manifest "$WORK/struct_out/manifest.csv" \
      --splits "$SPLITS" --out "$WORK/eval_task" $NN
  python -m neuroweave.integration.summarize --out "$WORK/eval_task"
fi

if has viz; then
  say "7. 시각화"
  python -m neuroweave.viz.make_report --struct-out "$WORK/struct_out" --eval-dir "$WORK/eval_task" \
      --trans-dir "$WORK/trans" --out "$WORK/viz_out" --n-subjects 10
  echo "  Windows 탐색기에서 열기: \\\\wsl\$\\Ubuntu-22.04${WORK}/viz_out/index.html"
fi
say "끝"

# struct_forecast — 구조(dwi·T1) 모듈 + 팀 EEG 레포(hbn-eeg-forecast) 통합 (Neuroweave)

**과제 (팀 EEG 레포와 동일)**: HBN surroundSupp 시각 자극 직후 **40 ms(10칸, 250 Hz)**를 보고 **이후 300 ms(75칸)**를 예측합니다.
**구조의 역할**: 팀 데이터 모델(AR, 신경망)의 예측에 개인 dwi 구조로 계산한 **전파 성분**을 얹습니다. 그 결과를 own / template / shuffled / none 구조로 비교하고, **시작 영역**(후두엽)을 추정합니다.

에포크 읽기, z-score, 잡음 제외, AR, 채점(`scores()`)은 **팀 코드를 import해서 그대로** 씁니다. 그래서 결과가 팀 README 표와 직접 비교됩니다.

## 0. T1 처리 모드 (현재 기본: 템플릿)

| | **template (기본)** | recon-all |
|---|---|---|
| 설치 | FSL, ANTs, MRtrix3, mne, nibabel (**FreeSurfer 불필요**) | + FreeSurfer 7 |
| 영역 분할(노드) | fsaverage DK68 분할을 ANTs로 개인 T1에 옮김 | 개인 recon-all aparc |
| 조직 분할(ACT) | `5ttgen fsl` (FAST/FIRST) | `5ttgen hsvs` |
| 리드필드 K | fsaverage 머리 + 표준 전극 배치, **모든 피험자 공통** (1번 계산·캐시) | 개인 BEM + 자동 정합 |
| dwi 커넥톰 W·L | **개인** (변함없음) | 개인 |
| 피험자당 T1 시간 | 약 20–40분 | 6–10시간 |

- 템플릿 모드에서 빠지는 개인화는 **T1 쪽**(개인 피질 경계, 개인 머리 리드필드)뿐입니다.
- own / template / shuffled / none 비교는 **dwi 구조**에 대한 비교라 그대로 성립합니다.
- 나중에 개인 T1을 쓰려면 `cfg.json`에서 `"t1_tool": "recon-all", "five_tt": "hsvs"`로 바꾸면 됩니다. 이때 `headmodel` 단계가 자동으로 들어갑니다.
- 템플릿 자원(fsaverage)은 처음 실행할 때 mne가 내려받습니다(인터넷 필요).

## 1. 전체 흐름

```
HBN_data/MRI ──(구조 쪽)──────────────────────────────────────────────┐
  T1w ─ recon-all ─ DK68·5tt         dwi ─ 전처리·FOD·ACT·SIFT2 ─ W, L, FA │ structure/build.py t1, dwi
  watershed BEM + 두피 + 자동 정합(trans) ← EEG_BIDS 휴지기 .set 전극 이름 │ structure/headmodel.py
  리드필드 K (129 × 68, 평균 기준)                                        │ structure/build.py prior
  → struct_out/priors/sub-ID_prior.npz                                   │
  코호트: QC · 팀 splits.json 분할 · train 합의 템플릿 · 구조 편차         │ structure/build.py cohort
  → struct_out/manifest.csv                                              ┘
HBN_data/EEG_BIDS ──(팀 EEG 레포)─────────────────────────────────────┐
  휴지기 → data/prep_npy/sub-ID.npy (+meta)      src.preprocess → scripts/convert_prep.py
  과제 → data/task_epochs/sub-ID.npz             src.task_epochs
  AR 기준선 / 신경망 → runs_task/<이름>/best.pt     src.task_baselines, src.task_train
                                                                       ┘
통합 평가 (이 저장소 integration/)
  팀 test 피험자마다: 팀 에포크·휴지기 + 구조 prior
  → 데이터 모델 예측 + 구조 보정 (4조건) + 기존 하이브리드 → 팀 scores() 채점
  → integration/summarize.py → summary.md, results.csv, figures/
```

## 2. 파일별 역할

| 파일 | 하는 일 |
|---|---|
| `structure/config.py` | 경로·파라미터 (`cfg.json`). MRI 파일명 패턴, FreeSurfer 폴더, 작업 폴더 |
| `structure/atlas.py` | DK68 노드 순서, MRtrix LUT, 후두엽 정답 영역 |
| `structure/pipeline.py`, `runner.py` | T1·dwi 명령 12단계 (FreeSurfer, MRtrix3, FSL, ANTs). 끝난 단계는 건너뜀 |
| `structure/connectome.py`, `anatomy.py` | 행렬 검증(크기·대칭·단위·반구), QC 지표, 영역 중심 좌표 |
| `structure/template_assets.py` | (템플릿 모드) fsaverage 내려받기, 뇌·분할 영상 변환, LUT 준비 |
| `structure/headmodel.py` | (recon-all 모드) watershed BEM, 두피 표면, 표준 전극 → 개인 두피 자동 정합 → `trans/sub-ID-trans.fif` |
| `structure/leadfield.py` | 영역 리드필드 K: 템플릿(fsaverage, 공통·캐시) 또는 개인 BEM. 라벨 부호 보정, 평균 기준 |
| `structure/cohort.py` | 템플릿(train 합의), 구조 편차(edge z, node_dev, global_dev), 이상치 |
| `structure/prior.py` | `StructuralPrior` 저장/읽기, `view(own/template/shuffled/none)` |
| `structure/build.py`, `report.py` | CLI `t1 / dwi / prior / all / cohort`, 코호트 보고서 |
| `dynamics/sgm.py` | 눈감음 휴지기 교차스펙트럼으로 개인 전도속도 v 등 적합 (Whittle) |
| `dynamics/propagation.py` | 영역 k 시작 → 섬유 따라 전파 → 두피 템플릿 G_k (250 Hz) |
| `integration/team_io.py` | 팀 레포 경로·분할·제외 목록·에포크·휴지기·채점을 팀 코드로 불러옴 |
| `integration/data_models.py` | 팀 AR(10, 60 s), 팀 신경망(best.pt)을 같은 형식으로 감쌈 |
| `integration/structural_correction.py` | 구조 보정: v 적합 → G_k → 첫 40 ms로 시작 영역·진폭 → 데이터 모델 예측과 결합 |
| `integration/check_inputs.py` | 실행 전 점검 (피험자 수 흐름, 분할 일치, 채널, 휴지기 길이) |
| `integration/run_task_eval.py` | 통합 평가 (샤드) |
| `integration/summarize.py` | 최종 표·검정·그림 |
| `viz/structure_figs.py` | 구조 그림: 피험자(행렬·길이–거리·뇌 투영·노드 편차·리드필드), 코호트(템플릿·QC·편차·사이트·정합 오차) |
| `viz/eval_figs.py` | 평가 그림: 방법별 R², 시점별 R², 피험자 대응 비교·개인화, 시작 위치·구조 이득, 피험자별 상세 |
| `viz/make_report.py` | 모든 그림 생성 + `index.html`로 묶기 |
| `jobs/*.sh` | 클러스터 실행 스크립트 (`jobsubmit` / `sbatch` 공용) |
| `jobs/local_pilot.sh` | 로컬(WSL) 파일럿: 선정 → 구조 → 팀 EEG 전처리 → 코호트 → 점검 → 평가 → 시각화 한 번에 |
| `tools/pick_pilot.py` | 파일럿 피험자 선정(train ≥3, 과제 있는 test ≥1), 경로 연결, cfg.json 자동 생성 |

## 3. 구조 보정 모델 (`integration/structural_correction.py`)

```
K_z   = K[팀 채널 순서] / ch_std             팀 데이터는 채널별 z-score → 같은 스케일
v     = SGM 적합(눈감음 휴지기, 조건별 W·L, K_z)
G_k   = K_z · 전파(영역 k 펄스, W, L/v, τ=75 ms, 이득 0.86)        (68, 85, 129)
배경  = 같은 사람 AR이 자극 전 이력에서 이어 그린 첫 40 ms
(k̂, â) = argmin ‖(ctx − 배경) − a·G_k[:10]‖²                       시작 영역·진폭
예측  = D(ctx) + â·G_k̂[10:85] − [D(â·G_k̂[:10]) − D(0)]             D = 팀 AR 또는 신경망
```
- 마지막 식은 데이터 모델이 첫 40 ms의 이벤트 성분을 "자기 방식으로 이어 그린 몫"을 빼고, 그 자리를 "구조 전파 방식"으로 바꾼 것입니다. D가 AR(선형)이면 정확한 분해이고, 신경망이면 근사입니다.
- `hybrid_original`은 기존 Neuroweave 방식입니다: AR(자극 전 → 85칸)[10:] + â·G_k̂[10:]
- `none` 조건은 전파 이득이 0으로, 국소 응답만 씁니다. 결합 구조는 같습니다.

## 4. 실행 순서 (HBN_data 기준)

```bash
# 0) 환경: python(numpy, scipy, pandas, matplotlib, pyyaml, mne, nibabel, torch), FreeSurfer 7, MRtrix3, FSL, ANTs
#    팀 레포가 이미 data/prep_npy, data/task_epochs, runs_full/splits.json 을 갖고 있어야 함
TEAM=~/workspace/hbn-eeg-forecast

# 1) 설정 + 피험자 목록 (dwi 있는 사람)
python -c "from struct_forecast.structure.config import StructConfig as C; C(bids_root='HBN_data/MRI').save('cfg.json')"
#    cfg.json의 t1w / dwi / fmap_ap / fmap_pa 패턴을 HBN_data/MRI/sub-*/ 실제 파일명에 맞게 수정, pe_dir 확인
sed 's/^sub-//' HBN_data/dwi_yes.txt > subjects.txt
python -m struct_forecast.structure.build all --sub $(head -1 subjects.txt) --config cfg.json --dry-run   # 명령 확인

# 2) 구조: 피험자별 (파일럿 3–5명 먼저 → cohort_qc 확인 → 전체)
jobsubmit -p <파티션> -c 8 -m 24G -t 3-00:00:00 bash struct_forecast/jobs/struct_batch.sh subjects.txt 1 20 cfg.json HBN_data/EEG_BIDS
#    (21–40, 41–60 … 나눠서 제출. 실패 피험자는 failed_<시작>_<끝>.txt, 로그는 logs/struct_<ID>.log)

# 3) 구조: 코호트 (팀 분할 사용 → 템플릿 = 팀 train 피험자)
bash struct_forecast/jobs/struct_cohort.sh cfg.json $TEAM/runs_full/splits.json participants.csv

# 4) 점검 → 통합 평가 → 요약
python -m struct_forecast.integration.check_inputs --team-root $TEAM --manifest struct_out/manifest.csv
for i in 0 1 2 3; do
  jobsubmit -p 4000ada -c 3 -m 20G -G 1 -t 0-12:00:00 bash struct_forecast/jobs/task_eval.sh $TEAM struct_out/manifest.csv $i 4 \
      --nn-run $TEAM/runs_task/ar_residual-none
done
python -m struct_forecast.integration.summarize --out eval_task --participants participants.csv

# 5) 시각화 (구조만 끝난 상태에서도 실행 가능: 없는 부분은 건너뜀)
python -m struct_forecast.viz.make_report --struct-out struct_out --eval-dir eval_task --trans-dir trans --out viz_out --n-subjects 6
#    → viz_out/index.html (그림 전체 + summary.md). 폴더째 내려받아 브라우저로 열기
```

`run_task_eval` 주요 옵션:

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--nn-run` | 없음 | 팀 신경망 폴더(best.pt). 없으면 AR만 |
| `--template` | `consensus` | `loo_mean`이면 기존 방식 (train 평균, 본인 제외) |
| `--fit-sec` | 60 | AR 적합 휴지기 길이. 팀과 같게 유지 |
| `--sgm-seconds` | 120 | v 적합에 쓰는 눈감음 휴지기 상한 |
| `--tau` / `--gain` | 0.075 / 0.86 | 전파 파라미터. 민감도 분석용 |
| `--conditions` | own,template,shuffled,none | 비교할 구조 조건 |
| `--limit` | 없음 | 앞 N명만 실행 (파일럿) |

## 5. 결과 읽는 법 (`eval_task/summary.md`)

1. **방법별 R²**: 팀 README 표와 같은 정의입니다(피험자별 R² → 피험자 평균).
   - 기준선: zero, persistence, erp_loo
   - 데이터 모델 단독: `ar10_60s`, `nn_*`
   - 데이터 모델 + 구조: `ar10_60s+struct`, `nn_*+struct` × 4조건
   - 기존 하이브리드: `hybrid_original` × 4조건
2. **구조 효과**:
   - 같은 데이터 모델 안에서 own과 template / shuffled / none 비교
   - own + 구조와 데이터 모델 단독 비교
   - 모두 피험자 단위 Wilcoxon 검정입니다.
3. **시작 위치**: 후두엽 8영역 top-1·top-5 적중률과 오차(mm). 우연 수준(8/68 ≈ 0.12)과 함께 봅니다.
4. **개인화**: own − template과 global_dev의 Spearman 상관
5. **보조 지표**: 사이트별 own − shuffled, 나이와 전도속도의 상관

## 6. 시각화로 보는 것 (`viz_out/index.html`)

| 그림 | 내용 | 확인할 점 |
|---|---|---|
| `structure_cohort.png` | 합의 템플릿, QC(밀도 vs 길이–거리 상관), 분할·사이트별 global_dev, 영역별 평균 편차, 정합 오차 | 제외 피험자, 사이트 편향, 정합 오차 10 mm 초과 |
| `structure_sub-ID.png` | 연결 강도·섬유 길이 행렬(L\|R), 길이 vs 거리, 위에서 본 뇌(노드 크기 = 연결 강도, 강한 엣지), 편차 큰 영역, 리드필드 두피 지도 | 반구 블록 구조, 길이 ≥ 거리, 좌우 대칭 |
| `eval_1_methods.png` | 기준선 · 데이터 모델 · +구조(4조건) · 기존 하이브리드 R² | own > shuffled > none 순서 |
| `eval_2_per_step.png` | 자극 후 시점별 R² (데이터 모델 단독 vs +구조 조건별) | 구조 이득이 나타나는 시간대 |
| `eval_3_paired_personalization.png` | 피험자별 own vs template / shuffled / none 산점도, 개인 이득 vs global_dev | 대각선 위 점 비율, ρ > 0 |
| `eval_4_localization_gain.png` | 후두엽 시작 위치 top-1·top-5(우연 수준 선), 위치 오차, +구조 − 단독 분포 | 우연 수준보다 높은지 |
| `eval_sub-ID.png` | 예측 파형(정답·데이터 모델·+구조 own/shuffled, 관측 40 ms 음영), 휴지기 스펙트럼 vs 모델(조건별 v), 조건별 추정 시작 영역 분포, own 템플릿 두피 지도(20–240 ms) | 시작 영역이 후두엽에 모이는지, 템플릿 전파 모양 |

피험자별 그림의 대상은 global_dev가 작은 사람, 중간인 사람, 큰 사람을 고르게 골라 그립니다. `--subjects`로 직접 지정할 수도 있습니다.
피험자별 평가 그림에 쓰는 데이터는 `run_task_eval`이 `eval_task/examples/sub-ID.npz`에 저장합니다(`--save-examples 5`가 기본값). 두피 지도는 mne가 설치되어 있어야 그려집니다.

## 7. 주의

- 첫 실행은 `--limit 3`이나 파일럿 4명으로 shape와 시간을 먼저 확인한다.
- 템플릿 모드는 T1 쪽 개인화(개인 피질 분할, 개인 머리 리드필드)를 쓰지 않는다. dwi 커넥톰은 개인 것이다.
- 팀 휴지기와 과제 데이터는 각자 통계로 z-score되어 있다. 리드필드는 과제 ch_std로 맞추므로 v 적합은 두 기록의 채널별 표준편차 비율이 비슷하다고 가정한다.
- recon-all 모드는 표준 전극 배치를 개인 두피에 자동 정합한다. 오차 중앙값이 10 mm를 넘으면 직접 확인한다.
- `--pilot-split`으로 만든 분할 결과는 코드 확인용이다. 수치를 해석하지 않는다.
- 팀 신경망의 `spatial=gcn`은 아직 연결하지 않았다.

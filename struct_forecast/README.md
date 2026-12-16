# neuroweave — 구조(dwi·T1) 모듈 + 팀 EEG 레포(hbn-eeg-forecast) 통합 (Neuroweave)

**과제 (팀 EEG 레포와 동일)**: HBN surroundSupp 시각 자극 직후 **40 ms(10칸, 250 Hz)**를 보고 **이후 300 ms(75칸)**를 예측합니다.
**구조의 역할**: 팀 데이터 모델(AR, 신경망)이 맞히지 못한 부분(잔차)의 평균을, 개인 dwi 구조로 계산한 **전파 템플릿**으로 다시 그려 예측에 더합니다. 그 결과를 own / shuffled / none 구조와, 구조를 쓰지 않는 대조(잔차 그대로, 잔차 축소)로 비교합니다.

에포크 읽기, z-score, 잡음 제외, AR, 채점(`scores()`)은 **팀 코드를 import해서 그대로** 씁니다. 신경망 예측은 팀이 만든 시행별 예측 파일(`sub-ID.npz`)을 읽습니다.

## 0. T1 처리 모드 (현재 기본: 템플릿)

| | **template (기본)** | recon-all |
|---|---|---|
| 설치 | FSL, ANTs, MRtrix3, mne, nibabel (**FreeSurfer 불필요**) | + FreeSurfer 7 |
| 영역 분할(노드) | fsaverage DK68 분할을 ANTs로 개인 T1에 옮김 | 개인 recon-all aparc |
| 조직 분할(ACT) | `5ttgen fsl` (FAST/FIRST) | `5ttgen hsvs` |
| 리드필드 K | fsaverage 머리 + 표준 전극 배치, **모든 피험자 공통** (1번 계산·캐시) | 개인 BEM + 자동 정합 |
| dwi 커넥톰 W·L | **개인** (섬유 100만 개) | 개인 |
| 피험자당 T1 시간 | 약 20–40분 | 6–10시간 |

- 템플릿 모드에서 빠지는 개인화는 **T1 쪽**(개인 피질 경계, 개인 머리 리드필드)뿐입니다.
- own / shuffled / none 비교는 **dwi 구조**에 대한 비교라 그대로 성립합니다.
- HCP T1이 없는 사이트는 VNavNorm 또는 VNav T1을 씁니다(`cfg.json`의 `t1w`에 `|`로 후보 지정).
- 개인 T1을 쓰려면 `cfg.json`에서 `"t1_tool": "recon-all", "five_tt": "hsvs"`로 바꿉니다. 이때 `headmodel` 단계가 자동으로 들어갑니다.
- 템플릿 자원(fsaverage)은 처음 실행할 때 mne가 내려받습니다(인터넷 필요).

## 1. 전체 흐름

```
HBN_data/MRI ──(구조 쪽)──────────────────────────────────────────────┐
  T1w ─ DK68·5tt (템플릿 정합)       dwi ─ 전처리·FOD·ACT·SIFT2 ─ W, L, FA │ structure/build.py t1, dwi
  리드필드 K (129 × 68, 평균 기준)                                        │ structure/build.py prior
  → struct_out/priors/sub-ID_prior.npz                                   │
  코호트: QC · 분할 · train 합의 템플릿 · 구조 편차                        │ structure/build.py cohort
  → struct_out/manifest.csv                                              ┘
HBN_data/EEG_BIDS ──(팀 EEG 레포)─────────────────────────────────────┐
  휴지기 → data/prep_npy/sub-ID.npy (+meta)      src.preprocess → scripts/convert_prep.py
  과제 → data/task_epochs/sub-ID.npz             src.task_epochs
  신경망 시행별 예측 → pred_all/<이름>/sub-ID.npz  (팀 제공)
  전극별 표준편차 → ch_std_all.npz                 (팀 제공, 과제 에포크가 없는 사람용)
                                                                       ┘
통합 평가 (이 저장소 integration/)
  대상자마다: 신경망 예측 + 실제값 + 구조 prior
  → 잔차 평균 → 구조 전파 템플릿에 투영 → 신경망 예측에 더함 → 팀 scores() 채점
  → integration/nn_struct_eval.py --summarize → summary.md
```

## 2. 파일별 역할

| 파일 | 하는 일 |
|---|---|
| `structure/config.py` | 경로·파라미터 (`cfg.json`). 파일 패턴은 `\|`로 여러 후보, `*` 와일드카드 지원 |
| `structure/atlas.py` | DK68 노드 순서, MRtrix LUT, 후두엽 8영역 |
| `structure/pipeline.py`, `runner.py` | T1·dwi 명령 단계 (MRtrix3, FSL, ANTs, 선택적으로 FreeSurfer). 끝난 단계는 건너뜀 |
| `structure/connectome.py`, `anatomy.py` | 행렬 검증(크기·대칭·단위·반구), QC 지표, 영역 중심 좌표 |
| `structure/template_assets.py` | (템플릿 모드) fsaverage 내려받기, 뇌·분할 영상 변환, LUT 준비 |
| `structure/headmodel.py` | (recon-all 모드) watershed BEM, 두피 표면, 표준 전극 → 개인 두피 자동 정합 |
| `structure/leadfield.py` | 영역 리드필드 K: 템플릿(fsaverage, 공통·캐시) 또는 개인 BEM |
| `structure/cohort.py` | 템플릿(train 합의), 구조 편차, 이상치 |
| `structure/prior.py` | `StructuralPrior` 저장/읽기, `view(own/template/shuffled/none)` |
| `structure/build.py`, `report.py` | CLI `t1 / dwi / prior / all / cohort`, 코호트 보고서 |
| `dynamics/propagation.py` | 영역 k 진입 → 섬유 따라 지연 전파 → 두피 템플릿 G_k (국소 응답: 1차 감쇠, 6 Hz, 10 Hz) |
| `dynamics/sgm.py` | 눈감음 휴지기 교차스펙트럼으로 전도속도 등 적합 (진단용) |
| `integration/team_io.py` | 팀 레포 경로·분할·제외 목록·에포크·휴지기·채점을 팀 코드로 불러옴 |
| `integration/data_models.py` | 팀 AR(10, 60 s), 팀 신경망(best.pt)을 같은 형식으로 감쌈 |
| `integration/struct_erp.py` | 구조 제약 ERP(`StructERP`)와 구조 없는 축소 대조(`ShrinkERP`) |
| `integration/nn_struct_eval.py` | **주 평가**: 팀 신경망 예측 + 구조 잔차 (조건별, 적은 시행 수 포함) |
| `integration/run_task_eval.py` | AR/신경망 + 구조 ERP 대상자 내 평가 (원시 평균 반응 결합 방식) |
| `integration/zeroshot_eval.py` | 대상자 간 평가 (본인 시행 없이 다른 사람 + 본인 구조로 예측) |
| `integration/structural_correction.py` | 전도속도 적합, 기존 시행별 시작 영역 추정 보정(`--legacy`) |
| `integration/check_inputs.py` | 실행 전 점검 (피험자 수 흐름, 분할 일치, 채널, 휴지기 길이) |
| `integration/summarize.py` | `run_task_eval` 결과 표·검정·그림 |
| `viz/structure_figs.py`, `eval_figs.py`, `make_report.py` | 구조·평가 그림, `index.html` |
| `viz/propagation_movie.py` | 2D 전파 영상 (위·옆 투영, 두피 지도, 엽별 곡선) |
| `viz/propagation_brain3d.py` | fsaverage 피질 표면 위 3D 전파 GIF (pyvista) |
| `tools/pick_pilot.py` | 피험자 선정(`--train`, `--test-list`), 경로 연결, `cfg.json` 생성 |
| `tools/pick_zeroshot.py` | zero-shot 대상자 선정 (사이트 비율 유지) |
| `jobs/local_pilot.sh` | 로컬(WSL): 선정 → 구조 → 팀 EEG 전처리 → 코호트 → 점검 → 평가 → 시각화 (`STEPS`로 단계 선택) |
| `jobs/*.sh` | 클러스터 실행 스크립트 (`jobsubmit` / `sbatch` 공용) |

## 3. 구조 결합 모델 (`integration/struct_erp.py`, `nn_struct_eval.py`)

첫 40 ms에는 사건 반응이 거의 없어서(시각피질 도달 약 50–60 ms) 시행마다 위치를 추정하지 않습니다. 대신 같은 사람 다른 시행의 잔차 평균을 구조 템플릿 공간에 투영해 씁니다.

```
K_z     = K[팀 채널 순서] / ch_std                          팀 데이터는 채널별 z-score
G_{k,f} = K_z · 전파(영역 k 펄스, W, L/v, 국소 응답 f, τ=75 ms, 이득 0.86)
          k ∈ 후두엽 8영역, f ∈ {1차 감쇠, 6 Hz, 10 Hz}
기저    = G_{k,f}(t − d)                                    d ∈ {20, 40, …, 120 ms}
rᵢ      = yᵢ − D(xᵢ)                                        D = 팀 신경망 (또는 AR)
R̂₋ᵢ    = 릿지 투영(본인 제외 잔차 평균 → 기저)              v, d, 릿지는 홀짝 분할로 선택
예측    = D(xᵢ) + R̂₋ᵢ
```
- 잔차 방식이라 데이터 모델이 이미 예측한 반응을 다시 더하지 않습니다. D가 선형이든 신경망이든 그대로 성립합니다.
- `run_task_eval`은 이전 방식 `D(ctx) + Ê[10:] − [D(Ê[:10]) − D(0)]`을 씁니다(AR에서 정확).
- `shuffled`는 영역 순서를 섞은 W·L, `none`은 전파 이득 0(진입 영역 국소 반응만)입니다. 기저 수와 선택 절차는 같습니다.
- 대조: `resid`(잔차 평균 그대로), `resid_shrink`(SVD 상위 k개 + α배 축소, k·α는 홀짝 분할로 선택).
- `resid_struct_a`: 구조 투영에 축소와 같은 α 후보로 크기 배율을 곱한 조건.

## 4. 실행 순서 (로컬 WSL 기준)

```bash
HBN=/mnt/c/.../HBN_data                 # EEG_BIDS/, MRI/
TEAM=/mnt/c/.../hbn-eeg-forecast-main
PRED=/mnt/c/.../pred_all/ar-learned-task-ft
WORK=$HOME/nw_pilot
export PYTHONPATH=<이 레포>:$PYTHONPATH

# 1) 피험자 선정 + 경로 연결 + cfg.json
python neuroweave/tools/pick_pilot.py --hbn $HBN --team $TEAM --work $WORK \
    --train <템플릿용 ID 3명, 쉼표> --test-list <평가 대상 목록.txt>

# 2) cfg.json 조정: 섬유 1M, 소표본 이상치 판정 끔, 사이트별 파일 이름 후보
python - <<EOF
import json; f="$WORK/cfg.json"; c=json.load(open(f))
c["n_streamlines"]="1M"; c.setdefault("extra",{})["min_outlier_n"]=999
t=c["t1w"]; c["t1w"]="|".join([t, t.replace("acq-HCP_T1w","acq-VNavNorm_T1w"), t.replace("acq-HCP_T1w","acq-VNav_T1w")])
d=c["fmap_ap"].rsplit("/",1)[0]
c["fmap_ap"]+="|"+d+"/sub-{sub}_*dir-AP*acq-dwi*_epi.nii.gz"
c["fmap_pa"]+="|"+d+"/sub-{sub}_*dir-PA*acq-dwi*_epi.nii.gz"
json.dump(c,open(f,"w"),indent=1)
EOF

# 3) 구조: 피험자별 prior (실패한 사람은 건너뜀, 다시 실행하면 이어서)
PARALLEL=2 STEPS="struct" nohup bash neuroweave/jobs/local_pilot.sh $HBN $TEAM $WORK > $WORK/logs/struct.log 2>&1 &

# 4) 코호트 (템플릿, 편차, manifest)
STEPS="cohort" bash neuroweave/jobs/local_pilot.sh $HBN $TEAM $WORK

# 5) 신경망 + 구조 평가 → 요약
for i in 0 1 2 3; do
  nohup python -u -m neuroweave.integration.nn_struct_eval --team-root $TEAM \
    --manifest $WORK/struct_out/manifest.csv --pred-dir $PRED --bases nn \
    --ch-std ch_std_all.npz --out eval_nn --n-shards 4 --shard $i > eval_nn_$i.log 2>&1 &
done
python -m neuroweave.integration.nn_struct_eval --summarize eval_nn

# 6) 시각화
python -m neuroweave.viz.make_report --struct-out $WORK/struct_out --eval-dir eval_task --out viz_out
python -m neuroweave.viz.propagation_brain3d --help
```

클러스터에서는 3)을 `jobs/struct_batch.sh`, 4)를 `jobs/struct_cohort.sh`, `run_task_eval`을 `jobs/task_eval.sh`로 나눠 제출합니다.

`nn_struct_eval` 주요 옵션:

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--pred-dir` | 필수 | 팀 신경망 예측 폴더 (`sub-ID.npz`: y, model, ar, ctx, ch_names) |
| `--ch-std` | 없음 | 과제 에포크가 없는 사람용 전극별 표준편차 (`ch_std_all.npz`) |
| `--bases` | nn,ar | 잔차를 계산할 데이터 모델 |
| `--conditions` | own,shuffled,none | 구조 조건 |
| `--entry` | occipital | 진입 영역 (후두엽 8개 / 68개 전부) |
| `--v-grid` | 3,5,7,10,15,20 | 전도속도 후보 (m/s) |
| `--delays-ms` | 20,…,120 | 피질 진입 지연 후보 |
| `--shots` / `--repeats` | 5,10,20 / 20 | 적은 시행 수 조건과 반복 횟수 |
| `--n-shards` / `--shard` | 1 / 0 | 나눠 실행 |

`run_task_eval` 주요 옵션: `--nn-run`(팀 신경망 폴더, 없으면 AR만), `--entry`, `--v-mode erp|rest`, `--shots`, `--legacy`(기존 시행별 보정), `--limit`.
`zeroshot_eval`: 본인 시행 없이 group / site / struct 가중 평균과 phys_own / shuffled / none / swap을 LOSO로 비교, Mantel 검정.

## 5. 결과 읽는 법 (`eval_nn/summary.md`)

1. **방법별 R²** (대상자별 R²의 중앙값, 평균)
   - `nn`: 신경망 단독
   - `nn+resid`: 잔차 평균 그대로 (구조 없음)
   - `nn+resid_shrink`: 잔차 축소 (구조 없음)
   - `nn+resid_struct` × own / shuffled / none
   - `@5`, `@10`, `@20`: 잔차 평균에 시행 n개만 쓴 조건
2. **대응 비교** (대상자 단위 Wilcoxon)
   - 구조 − 단독: 구조 결합이 신경망을 개선하는가
   - 구조 − 퍼짐 없음: 연결망 전파 계산이 기여하는가
   - 구조 − 섞은 배선: 실제 연결 위치가 중요한가
   - 구조 − 잔차 그대로 / 축소: 구조 없는 방법보다 나은가
   - 시행 n개 조건별 같은 비교

## 6. 시각화로 보는 것

| 그림 | 내용 | 확인할 점 |
|---|---|---|
| `structure_cohort.png` | 합의 템플릿, QC, 분할·사이트별 global_dev, 영역별 평균 편차 | 제외 피험자, 사이트 편향 |
| `structure_sub-ID.png` | 연결 강도·섬유 길이 행렬, 길이 vs 거리, 위에서 본 뇌, 편차 큰 영역, 리드필드 두피 지도 | 반구 블록 구조, 길이 ≥ 거리, 좌우 대칭 |
| `eval_1_methods.png` | 데이터 모델 · +평균 반응 · +축소 · +구조(조건별) R² | +구조 ≥ 단독, own vs shuffled·none |
| `eval_2_per_step.png` | 자극 후 시점별 R² | 단독은 ~160 ms에 0, 구조·평균 반응은 정점 부근 |
| `eval_3_paired_fewshot.png` | 피험자별 own vs shuffled / none / 평균 반응 산점도, 시행 수별 R² 곡선 | 시행이 적을 때 구조 곡선이 평균 반응보다 위인지 |
| `eval_4_localization_gain.png` | 후두엽 비중, 진입 지연 분포, 구조 − 평균 반응 분포 | 지연이 40–100 ms인지 |
| `brain3d_sub-ID.gif` | 피질 표면 위 0–300 ms 전파 (뒤 / 왼쪽 바깥 / 왼쪽 안쪽) | 후두엽에서 시작해 두정엽으로 번지는지 |

## 7. 주의

- 첫 실행은 `--limit 3`이나 파일럿 몇 명으로 shape와 시간을 먼저 확인한다.
- `pick_pilot.py`는 `cfg.json`을 다시 쓴다. 실행 후 4장 2)의 조정을 다시 적용한다.
- 같은 구조 처리를 두 번 동시에 띄우지 않는다. 같은 작업 폴더를 덮어쓴다.
- 구조 처리 중간 파일(`work/sub-ID`)은 사람당 수 GB다. prior가 만들어진 사람의 작업 폴더는 지워도 된다. WSL은 C: 가상 디스크라 공간 확보 후 `diskpart compact vdisk`가 필요하다.
- 방향 표시 없는 필드맵(`acq-dwi_run-01_epi`), 깨진 T1, bvec/bval 누락은 실패로 남고 건너뛴다.
- 팀 레포에 과제 에포크가 없는 사람은 `--ch-std`가 없으면 평가에서 빠진다.
- 템플릿 모드는 T1 쪽 개인화를 쓰지 않는다. dwi 커넥톰은 개인 것이다.
- `--pilot-split`으로 만든 분할 결과는 코드 확인용이다.

## 8. 결과 (89명, R² 중앙값)

| 방법 | 전체 시행 | 시행 5개 |
|---|---|---|
| 신경망 | 0.2149 | – |
| + 구조 (own) | 0.2298 | 0.2126 |
| + 구조 (shuffled) | 0.2303 | 0.2121 |
| + 구조 (none) | 0.2291 | 0.2115 |
| + 잔차 그대로 | 0.2352 | 0.0861 |
| + 잔차 축소 | 0.2359 | 0.2152 |

- 구조 − 신경망: +0.0085, 85/89, p < 0.001
- 구조 − 퍼짐 없음: +0.0004, 61/89, p < 0.001
- 구조 − 섞은 배선: +0.0001, p = 0.40
- 시행 5개: 구조 − 잔차 그대로 +0.124, 89/89
- 구조 없는 축소가 전 조건에서 소폭 우세

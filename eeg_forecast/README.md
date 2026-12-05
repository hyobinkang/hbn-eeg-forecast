# eeg_forecast

HBN 뇌파로 **시각 자극 직후 40 ms(10칸)를 보고 이후 300 ms(75칸)를 예측**하는 코드.
Neuroweave 프로젝트의 뇌파(데이터 모델) 파트. 아래 명령은 모두 이 폴더(`eeg_forecast/`)에서 실행.

## 폴더

```
configs/task.yaml          과제 데이터 설정 (전처리 값, 경로)
scripts/download_hbn.py    HBN 원본 받기
scripts/check_20hz.py      20 Hz 기기 잡음 점검 → 제외 목록 생성
scripts/job_*.sh           클러스터 Job 스크립트
src/task_epochs.py         전처리 + 자극 시점 기준으로 자르기
src/task_baselines.py      기준선 채점 (persistence, ERP 평균, AR, VAR)
src/task_linear.py         선형 비교 모델
src/task_train.py          신경망 학습 + 채점
src/model.py               신경망 몸통 (전극별 1D conv → GRU → 선형층)
src/preprocess.py, data.py, train.py   이전 단계(휴지기 1초 → 0.1초) 코드
data_lists/                대상자 명단, 제외 명단 (task_exclude.txt 3명, rest_exclude.txt 43명)
```

`data/`, `runs*/` 는 서버에만 있고 레포에는 올리지 않음.

## 데이터

| | 휴지기 | 과제 (surroundSupp) |
|---|---|---|
| 위치 | `data/prep_npy/{sub}.npy` + `.meta.npz` | `data/task_epochs/{sub}.npz` |
| 모양 | (시간, 129) z-score, float16 | `epochs` (에포크, 129, 175) µV |
| 대상자 | 1,656명 (train 1,160 / val 248 / test 248) | test 중 과제 기록이 있는 181명 |
| 용도 | 학습, AR 추정 | 평가 |

- 분할: `runs_full/splits.json` (사람 단위, seed 42)
- 과제 에포크: 자극 전 0.2초 ~ 후 0.5초, 250 Hz. 자극 시작 = 50번째 칸. 입력 = 50–59번째, 예측 대상 = 60–134번째
- npz 안의 `ch_names`(E1–E128, Cz), `ch_mean`, `ch_std`로 전극별 z-score
- 20 Hz 기기 잡음이 있는 3명은 평가에서 제외 → 178명 (`data_lists/task_exclude.txt`)
- 휴지기 기록에 같은 잡음이 있는 43명은 학습·검증에서 제외 (`data_lists/rest_exclude.txt`)

## 전처리

1–45 Hz 대역통과 + 60 Hz 노치 → 불량 전극 보간(로그 분산 robust z > 5) → 평균 기준 → 250 Hz → 전극별 z-score → |z| > 8 구간 제외.
ICA는 하지 않음.

R² 크기는 전처리에 따라 크게 달라짐 (고역통과를 0.1 Hz로 바꾸면 persistence가 −0.48 → +0.69).
**결과를 비교할 때는 이 레포의 전처리와 채점 코드를 그대로 쓸 것.**

## 채점

```python
from src.task_baselines import load_epochs, scores
x, sfreq, times, ch_names, d = load_epochs(path)   # x: (에포크, 시간, 전극)
sc = scores(pred, y)                                # pred, y: (에포크, 75, 129), z-score 단위
```

대상자별로 R²를 구해 대상자 평균을 보고. R² = 1 − Σ(y − ŷ)² / Σ(y − ȳ)².

## 실행

```bash
cd ~/workspace/hbn-eeg-forecast/eeg_forecast
# 기준선
jobsubmit -p 4000ada -c 3 -m 20G -G 1 -t 0-01:00:00 bash scripts/job_task_baselines.sh
# 신경망 (기본: 대상자별 AR 위에 보정 / --mode plain: 입력만)
jobsubmit -p 4000ada -c 3 -m 20G -G 1 -t 0-06:00:00 bash scripts/job_task_train.sh
jobsubmit -p 4000ada -c 3 -m 20G -G 1 -t 0-06:00:00 bash scripts/job_task_train.sh --mode plain
# 전극 간 혼합 추가
jobsubmit -p 4000ada -c 3 -m 20G -G 1 -t 0-06:00:00 bash scripts/job_task_train.sh --spatial learned
# 선형 비교
jobsubmit -p 4000ada -c 3 -m 20G -G 1 -t 0-02:00:00 bash scripts/job_task_linear.sh
# 결과 요약
python scripts/dump_results.py
```

## 현재 결과 (R² 대상자 평균)

| 방법 | R² (178명) |
|---|---|
| persistence | −0.407 |
| ERP 평균 | 0.027 |
| 전극별 AR(10), 휴지기 60초 | 0.147 |
| VAR(10), 휴지기 60초 | −0.047 |
| 선형 직접 예측 (1,160명으로 추정) | 0.169 |
| AR + 선형 보정 (1,160명으로 추정) | 0.178 |
| 신경망, AR 위에 보정 | 0.200 / 0.199 |
| 신경망, 입력만 | 0.195 / 0.196 |
| 신경망 + 전극 간 혼합, AR 위에 보정 | 0.207 / 0.208 |
| 신경망 + 전극 간 혼합, 입력만 | 0.210 / 0.211 |

선형과 신경망은 휴지기 잡음 기록을 제외하고 학습한 값. 신경망의 두 숫자는 두 번 학습한 결과.

- AR은 자극 후 약 150 ms까지 유효, 200 ms 이후는 어떤 방법도 거의 0
- 자극에 고정된 반응(ERP)은 단일 시행 분산의 약 3%, 후두부 190 ms 부근에 집중

## 구조 모델과 합칠 때

- 데이터 모델 출력: 에포크마다 (75, 129), 전극별 z-score 단위, 전극 순서는 `ch_names`
- 구조 모델 출력을 같은 단위·같은 전극 순서로 맞추면 `scores()`로 바로 평가 가능
- 구조 모델 코드는 레포의 `struct_forecast/` 폴더. 실행할 때 `--team-root`에 이 폴더(`.../hbn-eeg-forecast/eeg_forecast`)를 넘김
- 비교 기준: 전극 독립 약 0.20, 전극 간 혼합 약 0.21

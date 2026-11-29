# HBN EEG Forecasting — 시그널 파트

> **현재 목표 (2026-11~): 자극 직후 예측.** 시각 자극(surroundSupp)이 뜬 직후 40 ms(10칸)를 보고 이후 300 ms(75칸)를 예측.
> 아래 "자극 직후 예측" 절이 지금 쓰는 파이프라인이고, 그 뒤의 휴지기(1초→0.1초) 설명은 이전 단계 기록입니다.

## 자극 직후 예측 (현재)

```
scripts/download_hbn.py      과제 EEG 원본 받기 (configs/task.yaml, --ids 로 사람 목록 지정)
src/task_epochs.py           전처리 후 자극 시점 기준으로 자르기 → data/task_epochs/{sub}.npz
src/task_baselines.py        기준선 채점: zero / persistence / ERP 평균 / 전극별 AR / VAR
src/task_train.py            신경망: 휴지기로 학습 → 과제 에포크(test 사람)에서 채점
src/model.py                 신경망 몸통. forward(x, adj) 의 adj 가 구조 행렬이 들어갈 자리
```

**데이터 형식** `data/task_epochs/{sub}.npz`
- `epochs` (에포크 수, 129 전극, 175칸) µV, 250 Hz, 자극 전 0.2초 ~ 후 0.5초. 자극 시작 = 50번째 칸
- `ch_names`, `ch_mean`, `ch_std`(전극별 z-score용), `run`, `onset_sec`
- 읽기: `from src.task_baselines import load_epochs` → (에포크, 시간, 전극) 순서로 돌려줌

**전처리 (확정)**: 1–45 Hz + 60 Hz 노치, 불량 전극 보간(기준 5), 평균 기준, 250 Hz, 전극별 z-score,
|z|>8 에포크 제외. 설정별 비교 결과와 이유는 프로젝트 문서 `기준선-결과-로그` 참고.
R² 크기는 필터 설정에 크게 좌우되므로 **같은 전처리·같은 채점 코드**로만 비교할 것.

**채점**: `from src.task_baselines import scores` → `scores(pred, y)` (둘 다 (에포크, 75, 전극), z-score 단위).
사람별로 계산해 사람 평균을 낸다. R²: 1 = 완벽, 0 = 0 예측과 같음.

**평가 대상**: `runs_full/splits.json` 의 test 248명 중 surroundSupp 데이터가 있는 181명.

**기준선 (181명, R² 평균)**: persistence −0.42 / ERP 평균 0.03 / 전극별 AR(10) 휴지기 60초 **0.14** / VAR(10) 0 이하.
AR은 자극 후 약 150 ms까지 유효. 신경망·구조 결합이 넘어야 할 값은 AR.

```bash
# 기준선
jobsubmit -p 4000ada -c 3 -m 20G -G 1 -t 0-01:00:00 bash scripts/job_task_baselines.sh
# 신경망 (빠른 확인 → 본 실행)
jobsubmit -p 4000ada -c 3 -m 20G -G 1 -t 0-00:30:00 bash scripts/job_task_train.sh --max-subjects 30 --epochs 2 --test-limit 10 --name quick
jobsubmit -p 4000ada -c 3 -m 20G -G 1 -t 0-06:00:00 bash scripts/job_task_train.sh
```

**구조 결합 (팀원)**: `src/model.py` 의 `GraphConv` 가 참고 구현. `spatial="gcn"` 으로 만들고 `forward(x, adj)` 에
adj (N, N) 또는 (배치, N, N) 를 넣는다. **x 의 노드 순서 = adj 의 행/열 순서**여야 한다 (지금 x 는 전극 129개, `ch_names` 순서).
`src/task_train.py` 의 `TaskForecaster.forward(ctx, coef, adj)` 가 adj 를 그대로 전달한다.

---

# (이전 단계) 휴지기 1초 → 0.1초

HBN 휴지기(RestingState) EEG로 **과거 1초 → 미래 0.1초**를 예측하는 EEG-only 모델과 baseline.
H1("EEG only vs EEG + A_p")의 **비교 기준선**이고, 팀원의 GCN 병합 모델의 **몸통**이 됨.

```
scripts/download_hbn.py  원본 .set 받기 (OpenNeuro 공개 S3, 계정 불필요)
src/preprocess.py   필터 → 불량 채널 보간 → 평균 기준 → 250Hz → 눈 뜸/감음 구간
src/data.py         사람 단위 분할, 구간 안에서만 창 자르기, 사람·채널별 z-score
src/baselines.py    persistence, zero, VAR(10)
src/model.py        Temporal Encoder → [공간 섞기 자리] → GRU → 출력층
src/train.py        학습, 조기 종료, test 평가 (모델 vs baseline)
tests/make_fake_hbn.py  HBN과 같은 형식의 가짜 데이터 (실데이터 없이 코드 검증용)
```

## 1. 설치

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # GPU 서버면 torch는 CUDA 버전에 맞게 먼저 설치
```

## 2. 코드부터 검증 (데이터 없이, 약 5분)

```bash
python tests/make_fake_hbn.py --out data_fake/bids --n 6
python -m src.preprocess --config configs/fake.yaml
python -m src.train --config configs/fake.yaml --epochs 3
```
`[test]` 표가 나오면 정상. 가짜 데이터에선 모델이 VAR보다 30% 이상 좋게 나옴 (가짜라 규칙이 단순해서).

## 3. 실제 HBN

```bash
# 처음엔 20명만 (R1 기준 1명당 약 100MB)
python scripts/download_hbn.py --config configs/default.yaml --release R1 --max-subjects 20
python -m src.preprocess --config configs/default.yaml          # 1명당 수십 초
python -m src.train --config configs/default.yaml               # EEG-only
python -m src.train --config configs/default.yaml --spatial learned   # 대조군
```
### 학교 클러스터(cscloud)에서

- 프로젝트는 반드시 `~/workspace` 안에 둘 것 (Job은 여기에만 쓸 수 있음)
- 다운로드·환경 설치는 접속 서버에서 직접, **전처리·학습은 반드시 `jobsubmit`으로**
```bash
jobsubmit -p 4000ada -c 1 -m 8G  -G 1 -t 0-00:05:00 bash scripts/job_check.sh        # GPU 확인
jobsubmit -p 4000ada -c 3 -m 20G -G 1 -t 0-02:00:00 bash scripts/job_preprocess.sh   # 전처리
jobsubmit -p 4000ada -c 3 -m 20G -G 1 -t 0-06:00:00 bash scripts/job_train.sh none   # 학습
squeue -u "$USER"                      # 상태
cat ~/jobs/<JOB_ID>/stdout.log         # 결과
```

HBN 릴리스: R1=ds005505 … R8=ds005512, R9=ds005514, R10=ds005515, R11=ds005516 (ds005513 없음).
RestingState 파일 형식: EEGLAB `.set`, 129채널(E1–E128 + Cz), Cz 기준, 500Hz, 60Hz 전원.
이벤트: `instructed_toOpenEyes`(20초) / `instructed_toCloseEyes`(40초) 반복.

## 4. 결과 읽는 법

`runs/<이름>/metrics.json`, 콘솔 `[test]` 표:

| 항목 | 의미 |
|---|---|
| MSE | z-score 단위. **0 예측 ≈ 1.0** |
| VAR 대비 % | **+면 VAR보다 좋음.** 이게 진짜 기준 |
| persistence | 진동하는 뇌파에선 0 예측보다도 나쁠 수 있음. 최소 기준으로만 볼 것 |
| 눈 뜸 / 눈 감음 | 눈 감으면 알파파가 커져서 점수가 다르게 나옴 |
| mse_per_step | 미래 1칸~25칸 각각. 멀수록 커지는 게 정상 |

모든 실험은 `runs/splits.json`(사람 단위 분할)을 공유함. **이 파일을 지우면 실험끼리 비교 불가.**

## 5. 내가 정한 것 (팀원과 확인 필요)

| 결정 | 이유 |
|---|---|
| 입력 1초 → 출력 0.1초, 창 간격 0.5초 | 출발점. 팀 합의값 있으면 config만 바꾸면 됨 |
| 1–45Hz 필터, 250Hz, 평균 기준 | 휴지기 EEG에서 흔한 설정 |
| 눈 뜸/감음 둘 다 사용, 지시 후 2초 버림 | 정확한 시각은 아이트래킹 기준이라 (HBN 논문) 여유를 둠 |
| resting_start ~ 첫 지시 구간 제외 | 눈 상태가 확실하지 않음 |
| ICA 안 함 | 첫 버전 속도 우선. 눈 깜빡임 잡음은 남아 있음 |
| 채널(전극) 단위 129노드 | **source imaging 담당 미정.** 영역 단위가 되면 노드 수만 바뀜 |

## 6. 팀원 GCN과 합칠 때 약속

- `model.forward(x, adj)`: `x` = (배치, 시간, N), `adj` = (N, N) 또는 (배치, N, N)
- **x의 노드 순서 = A_p의 행/열 순서** (같은 아틀라스, 같은 순서). 어긋나면 엉뚱한 영역끼리 섞임
- GCN 자리는 `src/model.py`의 `self.spatial`. 참고 구현 `GraphConv` 있음
- 공정 비교: Encoder, GRU, 출력층, 학습 설정, `splits.json` 전부 동일. 바뀌는 건 `spatial`만

### H1을 위한 대조군이 왜 3개인가

| spatial | 노드끼리 섞기 | 질문 |
|---|---|---|
| `none` | 없음 | 기준 |
| `learned` | 데이터에서 자유롭게 학습 | 공간 섞기 "자체"가 도움 되나 |
| `gcn` + A_p | 구조적 연결대로 | **연결 정보가** 도움 되나 |

`gcn`이 `none`만 이기면 "그냥 노드끼리 섞어서 좋아진 것"일 수 있음. **`learned`까지 이겨야** A_p의 효과라고 주장하기 좋음.
(추가로 A_p를 무작위로 섞은 그래프도 대조군으로 넣으면 더 강함.)

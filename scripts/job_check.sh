#!/bin/bash
# GPU·패키지가 Job 안에서 제대로 보이는지 확인 (1분이면 끝)
# 제출: jobsubmit -p 4000ada -c 1 -m 8G -G 1 -t 0-00:05:00 bash scripts/job_check.sh
set -e
cd "$(dirname "$0")/.."
nvidia-smi || echo "nvidia-smi 없음"
PYTHONUNBUFFERED=1 conda run -n eeg --no-capture-output python -c "
import torch, mne, numpy
print('torch', torch.__version__, '| CUDA 사용 가능:', torch.cuda.is_available())
if torch.cuda.is_available(): print('GPU:', torch.cuda.get_device_name(0))
print('mne', mne.__version__)
"

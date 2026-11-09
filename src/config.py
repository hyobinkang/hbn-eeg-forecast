from pathlib import Path

import yaml


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def find_sets(bids_root, task="RestingState"):
    """bids_root 아래 모든 릴리스에서 RestingState .set 파일 찾기."""
    return sorted(Path(bids_root).glob(f"ds*/sub-*/eeg/sub-*_task-{task}_eeg.set"))

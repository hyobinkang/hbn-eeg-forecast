"""모델을 돌리지 않고 입력 파일만 점검한다.

팀 test, 과제 에포크, 구조 manifest가 겹치는 피험자 수를 센다.
구조 분할이 팀 분할과 같은지 확인한다.
피험자별 에포크 수, 휴지기 길이, 리드필드 채널을 확인한다.

사용: python -m struct_forecast.integration.check_inputs --team-root <팀 레포> --manifest struct_out/manifest.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from ..structure.prior import StructuralPrior
from .team_io import TeamRepo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--team-root", required=True)
    ap.add_argument("--team-config", default="configs/task.yaml")
    ap.add_argument("--splits", default="runs_full/splits.json")
    ap.add_argument("--exclude", default="data_lists/task_exclude.txt")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--max-subjects", type=int, default=5)
    a = ap.parse_args()
    team = TeamRepo(a.team_root, a.team_config)
    split, excl = team.splits(a.splits), team.exclude(a.exclude)
    man = pd.read_csv(a.manifest, dtype={"subject": str})
    man["subject"] = man.subject.str.replace("sub-", "", regex=False)
    have_ep = {p.stem.replace("sub-", "") for p in team.task_epochs.glob("sub-*.npz")}
    test = [s for s, k in split.items() if k == "test"]
    print(f"팀 분할: " + ", ".join(f"{k} {sum(v == k for v in split.values())}" for k in ("train", "val", "test")))
    print(f"test {len(test)} -> 제외 목록 뺀 {len([s for s in test if s not in excl])} -> 과제 에포크 있음 "
          f"{len([s for s in test if s not in excl and s in have_ep])} -> 구조 prior 있음 "
          f"{len([s for s in test if s not in excl and s in have_ep and s in set(man.subject)])}")
    mism = man[man.apply(lambda r: split.get(r.subject, "없음") != r.split, axis=1)]
    print(f"구조 manifest 분할이 팀 분할과 다른 피험자: {len(mism)}명"
          + ("  <- build cohort --split <team>/runs_full/splits.json 으로 다시 만들 것" if len(mism) else ""))
    tr_struct = set(man[man.split == "train"].subject)
    print(f"템플릿에 쓰인 train 피험자 {len(tr_struct)}명 (팀 train 중 구조 있는 사람)")

    ok = True
    todo = [s for s in test if s not in excl and s in have_ep and s in set(man.subject)][: a.max_subjects]
    for s in todo:
        print(f"\n== sub-{s}")
        p = StructuralPrior.load(man.set_index("subject").prior[s])
        ep = team.epochs(s, 10, 75, 8.0)
        print(f"  과제: 에포크 {len(ep['ctx'])}/{ep['n_all']} (|z|≤8), 채널 {len(ep['ch_names'])}, sfreq {ep['sfreq']}, "
              f"자극 전 {ep['pre'].shape[1]}칸")
        segs, _ = team.rest(s, None)
        closed, _ = team.rest(s, "eyes_closed")
        tot = lambda x: 0 if x is None else sum(len(q) for q in x) / team.sfreq
        print(f"  휴지기: 전체 {tot(segs):.0f} s, 눈감음 {tot(closed):.0f} s" + ("  <- AR 60 s 미만" if tot(segs) < 60 else ""))
        if p.K is None:
            print("  [error] prior에 리드필드 없음 (build prior --eeg-info --trans)")
            ok = False
            continue
        miss = [c for c in ep["ch_names"] if c not in (p.ch_names or [])]
        print(f"  리드필드 {p.K.shape}, 팀 채널 중 없는 것 {len(miss)}개 {miss[:5]}")
        print(f"  구조: global_dev {p.global_dev:.3f}, 템플릿 {'있음' if p.W_template is not None else '없음'}, "
              f"QC {'통과' if p.qc.get('pass') else p.qc.get('flags')}")
        ok &= not miss and p.W_template is not None
    print("\n" + ("점검 통과" if ok else "[error] 위 항목 확인"))


if __name__ == "__main__":
    main()

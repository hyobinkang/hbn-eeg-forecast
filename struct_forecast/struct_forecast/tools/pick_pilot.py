"""로컬 파일럿 준비: 피험자 선정, 경로 링크, cfg.json 생성.

조건
    템플릿용 train 피험자 3명 이상
    평가용 test 피험자 1명 이상 (surroundSupp 과제가 있거나 받을 수 있어야 한다)
--pilot-split을 주면 train이 부족할 때 test 일부를 템플릿용으로 쓴다. 코드 확인용이다.

하는 일
    pilot_subjects.txt, pilot_info.csv 작성
    pilot_mri/sub-ID 링크
    팀 레포 data/bids/dsPILOT/sub-ID/eeg 링크 (팀 전처리 코드가 찾는 구조)
    첫 피험자 파일명으로 cfg.json 패턴 작성

사용: python struct_forecast/tools/pick_pilot.py --hbn <HBN_data> --team <팀 레포> --work ~/nw_pilot
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from struct_forecast.structure.config import StructConfig  # noqa: E402


def walk_index(root, suffixes):
    """root 아래에서 suffix로 끝나는 파일을 (ID, suffix)별로 찾는다."""
    out = {}
    for dp, _, fs in os.walk(root):
        for f in fs:
            for suf in suffixes:
                if f.endswith(suf) and f.startswith("sub-"):
                    out[(f.split("_")[0][4:], suf)] = os.path.join(dp, f)
    return out


def subject_dirs(root):
    out = {}
    for dp, ds, _ in os.walk(root):
        for d in ds:
            if d.startswith("sub-"):
                out.setdefault(d[4:], os.path.join(dp, d))
        if dp.count(os.sep) - root.count(os.sep) >= 3:
            ds[:] = []
    return out


def pick_file(sdir, sub, must, prefer=()):
    cands = []
    for dp, _, fs in os.walk(sdir):
        for f in fs:
            if all(m in f for m in must):
                cands.append(os.path.relpath(os.path.join(dp, f), sdir))
    if not cands:
        return None
    cands.sort(key=lambda c: (-sum(p in c for p in prefer), len(c)))
    return cands[0].replace(sub, "{sub}")


def link(src, dst):
    if os.path.islink(dst) or os.path.exists(dst):
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    os.symlink(os.path.abspath(src), dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hbn", required=True, help="HBN 데이터 최상위 폴더 (보통 EEG_BIDS, MRI, dwi_yes.txt 포함)")
    ap.add_argument("--eeg-root", default=None, help="EEG BIDS 폴더 (기본: <hbn>/EEG_BIDS, 없으면 <hbn> 전체에서 찾음)")
    ap.add_argument("--mri-root", default=None, help="MRI 폴더 (기본: <hbn>/MRI, 없으면 <hbn> 전체에서 찾음)")
    ap.add_argument("--team", required=True, help="팀 레포 hbn-eeg-forecast 폴더")
    ap.add_argument("--work", default=os.path.expanduser("~/nw_pilot"))
    ap.add_argument("--n-train", type=int, default=3)
    ap.add_argument("--n-test", type=int, default=2)
    ap.add_argument("--t1-tool", default="template", choices=["template", "recon-all"],
                    help="template: FreeSurfer 없이 템플릿 분할/리드필드 (기본) / recon-all: 개인 FreeSurfer")
    ap.add_argument("--pilot-split", action="store_true",
                    help="train 피험자가 부족하면 test 피험자 일부를 템플릿용(가짜 train)으로 쓰는 파일럿 전용 분할 생성"
                         " (코드 확인용. 결과 수치는 논문에 쓰면 안 됨)")
    ap.add_argument("--subjects", default=None, help="직접 지정 (쉼표, sub- 없이). 분할 조건은 그대로 확인")
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)

    if not os.path.isdir(a.hbn):
        sys.exit(f"[error] 폴더 없음: {a.hbn}")
    eeg_root = a.eeg_root or (os.path.join(a.hbn, "EEG_BIDS") if os.path.isdir(os.path.join(a.hbn, "EEG_BIDS")) else a.hbn)
    mri_root = a.mri_root or (os.path.join(a.hbn, "MRI") if os.path.isdir(os.path.join(a.hbn, "MRI")) else a.hbn)
    dwi_list = os.path.join(a.hbn, "dwi_yes.txt")
    split = {}
    sj = json.load(open(os.path.join(a.team, "runs_full", "splits.json")))
    for k in ("train", "val", "test"):
        for s in sj[k]:
            split[s.replace("sub-", "")] = k
    excl = set()
    ex = os.path.join(a.team, "data_lists", "task_exclude.txt")
    if os.path.exists(ex):
        excl = {l.split()[0].replace("sub-", "") for l in open(ex) if l.strip() and not l.startswith("#")}
    print(f"EEG 색인: {eeg_root}\nMRI 색인: {mri_root}\n(처음 한 번 수십 초)…", flush=True)
    eeg = walk_index(eeg_root, ["_task-RestingState_eeg.set", "_task-surroundSupp_run-1_eeg.set"])
    dwi_files = walk_index(mri_root, ["_dwi.nii.gz"])
    mri = {s: os.path.dirname(os.path.dirname(p)) for (s, _), p in dwi_files.items()}     # sub-ID[/ses-*]/dwi/x 의 sub-ID 폴더
    mri = {s: (d if os.path.basename(d).startswith("sub-") else os.path.dirname(d)) for s, d in mri.items()}
    if os.path.exists(dwi_list):
        ids = [l.strip().replace("sub-", "") for l in open(dwi_list) if l.strip()]
    else:
        ids = sorted(mri)
        print(f"dwi_yes.txt 없음 -> dwi 파일이 있는 {len(ids)}명을 대상으로 함")
    print(f"찾은 것: 휴지기 EEG {sum(k[1].startswith('_task-Rest') for k in eeg)}명, "
          f"surroundSupp {sum('surround' in k[1] for k in eeg)}명, dwi {len(mri)}명")

    rows = []
    for s in ids:
        rest = eeg.get((s, "_task-RestingState_eeg.set"))
        rows.append({"subject": s, "split": split.get(s, "-"), "mri": s in mri, "rest": rest is not None,
                     "task": (s, "_task-surroundSupp_run-1_eeg.set") in eeg, "excluded": s in excl})
    ok = [r for r in rows if r["mri"] and r["rest"]]
    print(f"dwi_yes {len(ids)}명 -> MRI/휴지기 EEG 있음 {len(ok)}명 "
          f"(train {sum(r['split'] == 'train' for r in ok)}, test {sum(r['split'] == 'test' for r in ok)}, "
          f"test 중 과제 있음 {sum(r['split'] == 'test' and r['task'] and not r['excluded'] for r in ok)})")
    # 과제 EEG를 받을 수 있는 사람과 릴리스
    task_list = set()
    tl = os.path.join(a.team, "data_lists", "task_181.txt")
    if os.path.exists(tl):
        task_list = {l.split()[0].replace("sub-", "") for l in open(tl) if l.strip() and not l.startswith("#")}
    release = {}
    cf = os.path.join(a.team, "data_lists", "cohort_full_1691.csv")
    if os.path.exists(cf):
        import csv as _csv
        release = {r["participant_id"].replace("sub-", ""): r["release"] for r in _csv.DictReader(open(cf))}
    for r in rows:
        r["task_remote"] = r["subject"] in task_list and r["subject"] in release

    if a.subjects:
        want = [s.replace("sub-", "") for s in a.subjects.split(",")]
        chosen = [r for r in ok if r["subject"] in want]
        te = [r for r in chosen if r["split"] == "test"]
        tr = [r for r in chosen if r not in te]
    else:
        te_pool = [r for r in ok if r["split"] == "test" and not r["excluded"]]
        te = [r for r in te_pool if r["task"]][: a.n_test]
        if len(te) < a.n_test:                               # 로컬에 과제가 없으면 받을 수 있는 사람을 고른다
            te += [r for r in te_pool if not r["task"] and r["task_remote"]][: a.n_test - len(te)]
        tr = [r for r in ok if r["split"] == "train"][: a.n_train]
        if len(tr) < a.n_train and a.pilot_split:
            used = {r["subject"] for r in te}
            extra = [r for r in ok if r["subject"] not in used and r["split"] in ("test", "val")]
            tr += extra[: a.n_train - len(tr)]
        chosen = tr + te
    if len(tr) < 3 or len(te) < 1:
        hint = "" if a.pilot_split else "\n  -> 로컬에 train 피험자가 없으면 --pilot-split 을 붙이세요 (test 일부를 템플릿용으로 사용)"
        sys.exit(f"[error] 조건 부족: 템플릿용 {len(tr)}명(최소 3), 평가용 test {len(te)}명(최소 1){hint}")
    pseudo = [r["subject"] for r in tr if r["split"] != "train"]
    if pseudo:
        sp = {"train": [f"sub-{r['subject']}" for r in tr], "val": [], "test": [f"sub-{r['subject']}" for r in te],
              "_note": "파일럿 전용 분할: test 피험자를 템플릿용 train으로 사용. 코드 확인용, 결과 해석 금지"}
        json.dump(sp, open(os.path.join(a.work, "pilot_splits.json"), "w"), indent=1)
    need_task = [r["subject"] for r in te if not r["task"]]
    if need_task:
        with open(os.path.join(a.work, "task_download.csv"), "w") as f:
            f.write("participant_id,release\n" + "".join(f"{s},{release[s]}\n" for s in need_task if s in release))

    with open(os.path.join(a.work, "pilot_subjects.txt"), "w") as f:
        f.write("\n".join(r["subject"] for r in chosen) + "\n")
    import csv
    with open(os.path.join(a.work, "pilot_info.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(chosen[0]))
        w.writeheader()
        w.writerows(chosen)

    for r in chosen:
        s = r["subject"]
        link(mri[s], os.path.join(a.work, "pilot_mri", f"sub-{s}"))
        # 원본 폴더 구조와 상관없이 ds*/sub-ID/eeg/ 형태로 파일마다 링크한다
        dst = os.path.join(a.team, "data", "bids", "dsPILOT", f"sub-{s}", "eeg")
        srcs = {os.path.dirname(eeg[(s, k)]) for k in ("_task-RestingState_eeg.set", "_task-surroundSupp_run-1_eeg.set")
                if (s, k) in eeg}
        for d in srcs:
            for f in os.listdir(d):
                if f.startswith(f"sub-{s}_task-"):
                    link(os.path.join(d, f), os.path.join(dst, f))
    if not os.path.exists(os.path.join(a.team, "data", "bids_task")):
        link(os.path.join(a.team, "data", "bids"), os.path.join(a.team, "data", "bids_task"))

    s0 = chosen[0]["subject"]
    sdir = mri[s0]
    pat = {"t1w": pick_file(sdir, s0, ["T1w.nii"], prefer=("HCP",)),
           "dwi": pick_file(sdir, s0, ["dwi.nii"]),
           "fmap_ap": pick_file(sdir, s0, ["dir-AP", "epi.nii"], prefer=("dwi",)),
           "fmap_pa": pick_file(sdir, s0, ["dir-PA", "epi.nii"], prefer=("dwi",))}
    missing = [k for k, v in pat.items() if v is None]
    cfg = StructConfig(bids_root=os.path.join(a.work, "pilot_mri"),
                       subjects_dir=os.path.join(a.work, "freesurfer"),
                       work_dir=os.path.join(a.work, "work"), out_dir=os.path.join(a.work, "struct_out"),
                       nthreads=max(1, (os.cpu_count() or 2) - 1), t1_tool=a.t1_tool,
                       five_tt="fsl" if a.t1_tool == "template" else "hsvs")
    for k, v in pat.items():
        if v:
            setattr(cfg, k, "{bids}/sub-{sub}/" + v)
    cfg.save(os.path.join(a.work, "cfg.json"))

    print(f"\n선정 {len(chosen)}명:")
    for r in tr:
        print(f"  {r['subject']}  템플릿용 ({'train' if r['split'] == 'train' else '파일럿 가짜 train, 원래 ' + r['split']})")
    for r in te:
        print(f"  {r['subject']}  평가용 test  과제 {'있음' if r['task'] else '없음 -> 받아야 함'}")
    if pseudo:
        print(f"\n! 파일럿 전용 분할 저장: {a.work}/pilot_splits.json  (코드 확인용, 결과 수치 해석 금지)")
    if need_task:
        print(f"\n! 평가용 피험자의 과제 EEG(surroundSupp)를 받아야 합니다:\n"
              f"  cd {a.team} && python scripts/download_hbn.py --config configs/task.yaml "
              f"--ids {a.work}/task_download.csv --workers 2")
    print(f"\ncfg.json 파일 패턴 (sub-{s0} 기준):")
    for k, v in pat.items():
        print(f"  {k:8s} {v}")
    if missing:
        print(f"[error] 못 찾은 파일: {missing} -> {a.work}/cfg.json 직접 수정")
    print(f"\n-> {a.work}/pilot_subjects.txt, cfg.json, pilot_mri/, {a.team}/data/bids/dsPILOT/")
    print("  dwi의 .bvec/.bval이 .nii.gz와 같은 이름으로 옆에 있는지, cfg.json의 pe_dir(기본 AP)이 맞는지 확인")


if __name__ == "__main__":
    main()

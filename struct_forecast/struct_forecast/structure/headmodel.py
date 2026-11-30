"""recon-all 모드용 개인 헤드모델과 EEG-MRI 정합.

HBN에는 전극 디지타이즈 좌표가 없다. 표준 GSN-HydroCel-129 배치를 개인 두피에 맞춘다.

1. watershed BEM
2. 두피 표면
3. 추정 기준점으로 초기 정렬 후 ICP. 5 mm 넘게 떨어진 전극을 빼고 다시 ICP
4. sub-ID-trans.fif와 정합 오차를 저장한다. 오차 중앙값이 10 mm를 넘으면 직접 확인한다

사용: python -m struct_forecast.structure.headmodel --sub ID --subjects-dir freesurfer --eeg-info <휴지기 .set> --out-dir trans
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np


def ensure_bem(sub, subjects_dir):
    import mne
    bem_dir = os.path.join(subjects_dir, sub, "bem")
    if not os.path.exists(os.path.join(bem_dir, "inner_skull.surf")):
        mne.bem.make_watershed_bem(sub, subjects_dir=subjects_dir, overwrite=True, verbose="error")
    if not any(f.endswith("head-dense.fif") or f.endswith("head.fif") for f in os.listdir(bem_dir)):
        mne.bem.make_scalp_surfaces(sub, subjects_dir=subjects_dir, force=True, overwrite=True, verbose="error")


def fit_trans(sub, subjects_dir, eeg_info, montage="GSN-HydroCel-129"):
    import mne
    raw = mne.io.read_raw(eeg_info, preload=False, verbose="error")
    raw.set_montage(montage, match_case=False, on_missing="ignore")
    co = mne.coreg.Coregistration(raw.info, sub, subjects_dir, fiducials="estimated")
    co.fit_fiducials(verbose="error")
    co.fit_icp(n_iterations=20, nasion_weight=2.0, verbose="error")
    co.omit_head_shape_points(distance=5.0 / 1000)
    co.fit_icp(n_iterations=20, nasion_weight=2.0, verbose="error")
    err_mm = co.compute_dig_mri_distances() * 1000
    return co.trans, err_mm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True, help="FreeSurfer 피험자 이름 (sub- 없이)")
    ap.add_argument("--subjects-dir", required=True)
    ap.add_argument("--eeg-info", required=True, help="BIDS 휴지기 .set (전극 이름)")
    ap.add_argument("--out-dir", default="trans")
    a = ap.parse_args()
    import mne
    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, f"sub-{a.sub}-trans.fif")
    ensure_bem(a.sub, a.subjects_dir)
    if os.path.exists(out):
        print(f"이미 있음: {out}")
        return
    trans, err = fit_trans(a.sub, a.subjects_dir, a.eeg_info)
    mne.write_trans(out, trans, overwrite=True)
    rep = {"subject": a.sub, "median_err_mm": float(np.median(err)), "max_err_mm": float(np.max(err)),
           "flag": bool(np.median(err) > 10)}
    json.dump(rep, open(out.replace("-trans.fif", "-coreg.json"), "w"))
    print(f"저장 {out}  정합 오차 중앙값 {rep['median_err_mm']:.1f} mm" + ("  <- 확인 필요" if rep["flag"] else ""))


if __name__ == "__main__":
    main()

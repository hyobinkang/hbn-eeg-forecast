"""템플릿 모드 자원 준비. 처음 한 번만 실행한다.

mne의 fsaverage를 받아 뇌 영상, aparc+aseg, LUT를 nii와 txt로 만들고 assets.json에 경로를 적는다.
리드필드는 피험자와 무관해서 처음 한 번 계산하고 캐시한다.

사용: python -m struct_forecast.structure.template_assets --out ~/nw_pilot/work/template
"""
from __future__ import annotations

import argparse
import json
import os
import shutil


def prepare(out_dir: str) -> dict:
    out_dir = os.path.abspath(out_dir)
    manifest = os.path.join(out_dir, "assets.json")
    if os.path.exists(manifest):
        return json.load(open(manifest))
    import mne
    import nibabel as nib
    os.makedirs(out_dir, exist_ok=True)
    fs_dir = str(mne.datasets.fetch_fsaverage(subjects_dir=out_dir, verbose="error"))
    paths = {"subjects_dir": os.path.dirname(fs_dir), "subject": "fsaverage"}
    for key, cands in (("brain", ("brain.mgz", "T1.mgz")), ("aparc", ("aparc+aseg.mgz",))):
        found = [c for c in cands if os.path.exists(os.path.join(fs_dir, "mri", c))]
        if not found:
            raise FileNotFoundError(f"{fs_dir}/mri/{cands[0]} 없음 (mne fsaverage 버전 확인)")
        src = found[0]
        mgz = os.path.join(fs_dir, "mri", src)
        dst = os.path.join(out_dir, f"tpl_{src.replace('.mgz', '.nii.gz')}")
        nib.save(nib.Nifti1Image.from_image(nib.load(mgz)), dst)
        paths[key] = dst
    lut = os.path.join(os.path.dirname(mne.__file__), "data", "FreeSurferColorLUT.txt")
    shutil.copy(lut, os.path.join(out_dir, "FreeSurferColorLUT.txt"))
    paths["lut"] = os.path.join(out_dir, "FreeSurferColorLUT.txt")
    paths["src"] = os.path.join(fs_dir, "bem", "fsaverage-ico-5-src.fif")
    paths["bem"] = os.path.join(fs_dir, "bem", "fsaverage-5120-5120-5120-bem-sol.fif")
    for k in ("src", "bem"):
        if not os.path.exists(paths[k]):
            raise FileNotFoundError(paths[k])
    json.dump(paths, open(manifest, "w"), indent=1)
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    p = prepare(a.out)
    print(json.dumps(p, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

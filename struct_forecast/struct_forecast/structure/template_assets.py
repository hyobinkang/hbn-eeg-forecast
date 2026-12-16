# 템플릿 모드 자원 준비

from __future__ import annotations

import argparse
import json
import os
import shutil


# fsaverage 영상, LUT 준비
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


# 템플릿 자원 준비 실행
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    p = prepare(a.out)
    print(json.dumps(p, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

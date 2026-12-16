# zero-shot 대상자 선정

import argparse
import glob
import os

import numpy as np
import pandas as pd


# zero-shot 대상자 선정
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", required=True, help="hbn_check.tsv")
    ap.add_argument("--work", default=os.path.expanduser("~/nw_pilot"))
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--exclude", default="", help="뺄 대상자 (쉼표)")
    ap.add_argument("--skip", default="", help="목록에서 뺄 템플릿용 대상자 (쉼표)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = pd.read_csv(a.check, sep="\t")
    d["id"] = d["sub"].str.replace("sub-", "", regex=False)
    bad = {x.replace("sub-", "") for x in (a.exclude + "," + a.skip).split(",") if x}
    ok = d[(d.eeg_bids_release.astype(str) != "NA") & d.eeg_bids_release.notna() & (d.n_rest_eeg_files > 0)
           & (d.n_dwi_nii == 2) & (d.n_fmap_nii >= 4) & ~d.id.isin(bad)].copy()
    done = {os.path.basename(p)[4:-10] for p in glob.glob(os.path.join(a.work, "struct_out", "priors", "sub-*_prior.npz"))}
    first = ok[ok.id.isin(done)]
    rest = ok[~ok.id.isin(done)]
    need = max(0, a.n - len(first))
    rng = np.random.default_rng(a.seed)
    share = rest.mri_site.value_counts(normalize=True)
    pick = []
    for site, frac in share.items():
        pool = rest[rest.mri_site == site].id.tolist()
        k = min(len(pool), int(round(need * frac)))
        pick += list(rng.choice(pool, size=k, replace=False))
    if len(pick) < need:
        left = [x for x in rest.id if x not in pick]
        pick += list(rng.choice(left, size=min(need - len(pick), len(left)), replace=False))
    sel = list(first.id) + pick[:need]
    with open(a.out, "w") as f:
        f.write("\n".join(sel) + "\n")
    s = ok.set_index("id").loc[sel]
    print(f"조건 통과 {len(ok)}명 -> 선택 {len(sel)}명 (이미 처리 {len(first)}명 + 새로 {len(sel) - len(first)}명)")
    print("사이트:", s.mri_site.value_counts().to_dict())
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()

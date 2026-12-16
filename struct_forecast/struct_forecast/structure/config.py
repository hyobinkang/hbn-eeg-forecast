# 구조 처리 설정

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field


# 구조 처리 설정
@dataclass
class StructConfig:
    bids_root: str = "bids"
    t1w: str = "{bids}/sub-{sub}/anat/sub-{sub}_acq-HCP_T1w.nii.gz"
    dwi: str = "{bids}/sub-{sub}/dwi/sub-{sub}_acq-64dir_dwi.nii.gz"
    fmap_ap: str = "{bids}/sub-{sub}/fmap/sub-{sub}_acq-dwi_dir-AP_epi.nii.gz"
    fmap_pa: str = "{bids}/sub-{sub}/fmap/sub-{sub}_acq-dwi_dir-PA_epi.nii.gz"
    dwi_preproc: str = ""
    dwi_preproc_mask: str = ""
    subjects_dir: str = "freesurfer"
    work_dir: str = "work"
    out_dir: str = "struct_out"
    fs_lut: str = "$FREESURFER_HOME/FreeSurferColorLUT.txt"
    t1_tool: str = "template"
    five_tt: str = "fsl"
    template_dir: str = ""
    pe_dir: str = "AP"
    n_streamlines: str = "10M"
    tck_backtrack: bool = True
    nthreads: int = 8
    log_weights: bool = True
    density: float | None = None
    consensus_frac: float = 0.5
    length_max_mm: float = 250.0
    qc_min_density: float = 0.15
    qc_max_isolated: int = 0
    qc_min_len_dist_r: float = 0.5
    qc_outlier_z: float = 3.0
    extra: dict = field(default_factory=dict)

    # 패턴을 실제 파일 경로로 변환
    def path(self, key: str, sub: str) -> str:
        import glob
        import os
        cands = [c.format(bids=self.bids_root, sub=sub) for c in getattr(self, key).split("|")]
        for p in cands:
            hits = sorted(glob.glob(p)) if "*" in p else ([p] if p and os.path.exists(p) else [])
            if hits:
                return hits[0]
        return cands[0]

    # 템플릿 폴더 경로
    @property
    def template_path(self) -> str:
        import os
        return self.template_dir or os.path.join(self.work_dir, "template")

    # 설정 저장
    def save(self, p: str):
        json.dump(asdict(self), open(p, "w"), indent=1)

    # 설정 읽기
    @staticmethod
    def load(p: str) -> "StructConfig":
        return StructConfig(**json.load(open(p)))

    # 설정 해시
    def digest(self) -> str:
        return hashlib.sha1(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:10]

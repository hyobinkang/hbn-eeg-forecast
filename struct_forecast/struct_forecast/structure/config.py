"""구조 모듈 설정. JSON으로 저장하고 불러온다."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field


@dataclass
class StructConfig:
    # 경로. {sub}는 피험자 ID로 바뀐다
    bids_root: str = "bids"                       # HBN MRI BIDS 루트
    t1w: str = "{bids}/sub-{sub}/anat/sub-{sub}_acq-HCP_T1w.nii.gz"
    dwi: str = "{bids}/sub-{sub}/dwi/sub-{sub}_acq-64dir_dwi.nii.gz"
    fmap_ap: str = "{bids}/sub-{sub}/fmap/sub-{sub}_acq-dwi_dir-AP_epi.nii.gz"
    fmap_pa: str = "{bids}/sub-{sub}/fmap/sub-{sub}_acq-dwi_dir-PA_epi.nii.gz"
    # 전처리된 dwi (예: HBN-POD2 QSIPrep). 지정하면 denoise, topup, eddy, bias 단계를 건너뛴다
    # 예: /data/HBN-POD2/derivatives/qsiprep/sub-{sub}/ses-*/dwi/sub-{sub}_ses-*_space-T1w_desc-preproc_dwi.nii.gz
    dwi_preproc: str = ""
    dwi_preproc_mask: str = ""
    subjects_dir: str = "freesurfer"              # FreeSurfer SUBJECTS_DIR
    work_dir: str = "work"                        # 피험자별 중간 파일
    out_dir: str = "struct_out"                   # 최종 결과
    fs_lut: str = "$FREESURFER_HOME/FreeSurferColorLUT.txt"
    # T1
    t1_tool: str = "template"                     # template | recon-all | fastsurfer
    five_tt: str = "fsl"                          # fsl | hsvs (hsvs는 FreeSurfer 결과가 필요하다)
    template_dir: str = ""                        # 비우면 <work_dir>/template
    # dwi
    pe_dir: str = "AP"                            # dwi 위상부호화 방향
    n_streamlines: str = "10M"
    tck_backtrack: bool = True
    nthreads: int = 8
    # 후처리
    log_weights: bool = True
    density: float | None = None                  # 상위 비율만 남긴다. None이면 전부
    consensus_frac: float = 0.5                   # train 중 이 비율 이상에 있는 엣지만 템플릿에 넣는다
    length_max_mm: float = 250.0
    # QC 기준
    qc_min_density: float = 0.15
    qc_max_isolated: int = 0
    qc_min_len_dist_r: float = 0.5
    qc_outlier_z: float = 3.0
    extra: dict = field(default_factory=dict)

    def path(self, key: str, sub: str) -> str:
        p = getattr(self, key).format(bids=self.bids_root, sub=sub)
        if "*" in p:                                   # 와일드카드면 첫 번째 파일을 쓴다
            import glob
            hits = sorted(glob.glob(p))
            p = hits[0] if hits else p
        return p

    @property
    def template_path(self) -> str:
        import os
        return self.template_dir or os.path.join(self.work_dir, "template")

    def save(self, p: str):
        json.dump(asdict(self), open(p, "w"), indent=1)

    @staticmethod
    def load(p: str) -> "StructConfig":
        return StructConfig(**json.load(open(p)))

    def digest(self) -> str:
        return hashlib.sha1(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:10]

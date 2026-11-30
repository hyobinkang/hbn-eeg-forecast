"""T1, dwi 처리 명령 목록 (MRtrix3, FSL, ANTs, 선택적으로 FreeSurfer).

T1 템플릿 모드
    t1.brain              bet
    t1.5tt                5ttgen fsl
    t1.register_template  fsaverage 뇌를 개인 T1에 정합 (ANTs)
    t1.nodes              fsaverage aparc+aseg를 개인 T1로 옮기고 labelconvert
T1 recon-all 모드
    t1.recon, t1.export, t1.5tt (hsvs), t1.nodes

dwi
    dwi.import, dwi.denoise, dwi.preproc (topup, eddy, bias, mask)
    dwi.fod      dhollander 응답, msmt_csd, mtnormalise
    dwi.fa       b<=1000 셸로 텐서 FA
    dwi.register 평균 b0와 T1 정합 후 5tt, 노드 영상을 dwi 공간으로 옮긴다
    dwi.track    ACT 트랙토그래피, SIFT2
    dwi.connectome  weight, length(mm), fa, count
"""
from __future__ import annotations

import os

from .atlas import write_mrtrix_lut
from .runner import Step


def _paths(cfg, sub):
    w = os.path.join(cfg.work_dir, f"sub-{sub}")
    return w, os.path.join(cfg.subjects_dir, sub), os.path.join(w, "conn")


def t1_steps(cfg, sub) -> list[Step]:
    w, fsd, _ = _paths(cfg, sub)
    t1 = cfg.path("t1w", sub)
    n = cfg.nthreads
    lut = os.path.join(cfg.work_dir, "dk68_lut.txt")
    os.makedirs(cfg.work_dir, exist_ok=True)
    if not os.path.exists(lut):
        write_mrtrix_lut(lut)
    if cfg.t1_tool == "template":
        return t1_template_steps(cfg, sub, w, t1, n, lut)
    if cfg.t1_tool == "recon-all":
        recon = Step("t1.recon", f"recon-all -s {sub} -i {t1} -all -sd {cfg.subjects_dir} -openmp {n}",
                     [f"{fsd}/mri/aparc+aseg.mgz", f"{fsd}/mri/brain.mgz"])
    elif cfg.t1_tool == "fastsurfer":
        # FastSurfer 기본 출력은 DKT다. aparc+aseg.mgz(DK)가 있는지 확인해야 한다
        recon = Step("t1.recon", f"run_fastsurfer.sh --t1 {t1} --sid {sub} --sd {cfg.subjects_dir} "
                     f"--fs_license $FS_LICENSE --threads {n}",
                     [f"{fsd}/mri/aparc+aseg.mgz", f"{fsd}/mri/brain.mgz"])
    else:
        raise ValueError(cfg.t1_tool)
    five = (f"5ttgen hsvs {fsd} {w}/5tt_T1.mif -nthreads {n}" if cfg.five_tt == "hsvs"
            else f"5ttgen fsl {w}/T1_brain.nii.gz {w}/5tt_T1.mif -premasked -nthreads {n}")
    return [
        recon,
        Step("t1.export", f"mkdir -p {w} && mrconvert {fsd}/mri/brain.mgz {w}/T1_brain.nii.gz -force",
             [f"{w}/T1_brain.nii.gz"], tool="mrconvert"),
        Step("t1.5tt", five, [f"{w}/5tt_T1.mif"]),
        Step("t1.nodes", f"labelconvert {fsd}/mri/aparc+aseg.mgz {cfg.fs_lut} {lut} {w}/nodes_T1.mif -force "
             f"&& mrconvert {w}/nodes_T1.mif {w}/nodes_T1.nii.gz -force",
             [f"{w}/nodes_T1.mif", f"{w}/nodes_T1.nii.gz"]),
    ]


def t1_template_steps(cfg, sub, w, t1, n, lut) -> list[Step]:
    """템플릿 모드 T1 처리. FreeSurfer 없이 bet, 5ttgen fsl, ANTs 정합으로 노드를 만든다.

    템플릿 자원은 template_assets.py로 먼저 준비한다.
    """
    import json
    mf = os.path.join(cfg.template_path, "assets.json")
    if not os.path.exists(mf):
        raise FileNotFoundError(f"{mf} 없음 -> 먼저 python -m struct_forecast.structure.template_assets --out {cfg.template_path}")
    a = json.load(open(mf))
    return [
        Step("t1.brain", f"mkdir -p {w} && bet {t1} {w}/T1_brain.nii.gz -R -f 0.3",
             [f"{w}/T1_brain.nii.gz"], tool="bet"),
        Step("t1.5tt", f"5ttgen fsl {w}/T1_brain.nii.gz {w}/5tt_T1.mif -premasked -nthreads {n} -force",
             [f"{w}/5tt_T1.mif"], tool="5ttgen"),
        Step("t1.register_template",
             f"antsRegistrationSyNQuick.sh -d 3 -f {w}/T1_brain.nii.gz -m {a['brain']} -o {w}/tpl2sub_ -t s -n {n}",
             [f"{w}/tpl2sub_1Warp.nii.gz", f"{w}/tpl2sub_0GenericAffine.mat"], tool="antsRegistrationSyNQuick.sh"),
        Step("t1.nodes",
             f"antsApplyTransforms -d 3 -i {a['aparc']} -r {w}/T1_brain.nii.gz -o {w}/aparc+aseg_sub.nii.gz "
             f"-n GenericLabel -t {w}/tpl2sub_1Warp.nii.gz -t {w}/tpl2sub_0GenericAffine.mat "
             f"&& labelconvert {w}/aparc+aseg_sub.nii.gz {a['lut']} {lut} {w}/nodes_T1.mif -force "
             f"&& mrconvert {w}/nodes_T1.mif {w}/nodes_T1.nii.gz -force",
             [f"{w}/nodes_T1.mif", f"{w}/nodes_T1.nii.gz"], tool="antsApplyTransforms"),
    ]


def dwi_steps(cfg, sub) -> list[Step]:
    w, _, c = _paths(cfg, sub)
    n = cfg.nthreads
    dwi = cfg.path("dwi", sub)
    stem = dwi[:-7] if dwi.endswith(".nii.gz") else os.path.splitext(dwi)[0]
    bt = "-backtrack " if cfg.tck_backtrack else ""
    tc = f"tck2connectome -symmetric -zero_diagonal -nthreads {n} -force"
    if cfg.dwi_preproc:
        pre = cfg.path("dwi_preproc", sub)
        pst = pre[:-7] if pre.endswith(".nii.gz") else os.path.splitext(pre)[0]
        mask = (f"mrconvert {cfg.path('dwi_preproc_mask', sub)} {w}/mask.mif -datatype bit -force"
                if cfg.dwi_preproc_mask else f"dwi2mask {w}/dwi.mif {w}/mask.mif -force")
        head = [Step("dwi.import_preprocessed",
                     f"mkdir -p {w} {c} && mrconvert {pre} -fslgrad {pst}.bvec {pst}.bval {w}/dwi.mif -force && {mask}",
                     [f"{w}/dwi.mif", f"{w}/mask.mif"], tool="mrconvert")]
    else:
        head = None
    steps = [
        Step("dwi.import", f"mkdir -p {w} {c} && mrconvert {dwi} -fslgrad {stem}.bvec {stem}.bval {w}/dwi_raw.mif -force",
             [f"{w}/dwi_raw.mif"], tool="mrconvert"),
        Step("dwi.denoise", f"dwidenoise {w}/dwi_raw.mif {w}/dwi_den.mif -noise {w}/noise.mif -nthreads {n} -force "
             f"&& mrdegibbs {w}/dwi_den.mif {w}/dwi_gibbs.mif -nthreads {n} -force", [f"{w}/dwi_gibbs.mif"]),
        Step("dwi.preproc",
             f"mrcat {cfg.path('fmap_ap', sub)} {cfg.path('fmap_pa', sub)} {w}/b0_pair.mif -axis 3 -force "
             f"&& dwifslpreproc {w}/dwi_gibbs.mif {w}/dwi_pre.mif -rpe_pair -se_epi {w}/b0_pair.mif "
             f"-pe_dir {cfg.pe_dir} -align_seepi -eddy_options \" --slm=linear\" -nthreads {n} -force "
             f"&& dwibiascorrect ants {w}/dwi_pre.mif {w}/dwi.mif -force "
             f"&& dwi2mask {w}/dwi.mif {w}/mask.mif -force",
             [f"{w}/dwi.mif", f"{w}/mask.mif"], tool="mrcat"),
        Step("dwi.fod",
             f"dwi2response dhollander {w}/dwi.mif {w}/wm.txt {w}/gm.txt {w}/csf.txt -mask {w}/mask.mif -force "
             f"&& dwi2fod msmt_csd {w}/dwi.mif -mask {w}/mask.mif {w}/wm.txt {w}/wmfod.mif "
             f"{w}/gm.txt {w}/gmfod.mif {w}/csf.txt {w}/csffod.mif -nthreads {n} -force "
             f"&& mtnormalise {w}/wmfod.mif {w}/wmfod_norm.mif {w}/gmfod.mif {w}/gmfod_norm.mif "
             f"{w}/csffod.mif {w}/csffod_norm.mif -mask {w}/mask.mif -force",
             [f"{w}/wmfod_norm.mif"], tool="dwi2response"),
        Step("dwi.fa",
             f"dwiextract {w}/dwi.mif -shells 0,1000 - | dwi2tensor - -mask {w}/mask.mif {w}/tensor.mif -force "
             f"&& tensor2metric {w}/tensor.mif -fa {w}/fa.mif -force", [f"{w}/fa.mif"], tool="dwiextract"),
        Step("dwi.register",
             f"dwiextract {w}/dwi.mif - -bzero | mrmath - mean {w}/mean_b0.nii.gz -axis 3 -force "
             f"&& flirt -in {w}/mean_b0.nii.gz -ref {w}/T1_brain.nii.gz -dof 6 -cost normmi -omat {w}/diff2struct_fsl.mat "
             f"&& transformconvert {w}/diff2struct_fsl.mat {w}/mean_b0.nii.gz {w}/T1_brain.nii.gz flirt_import "
             f"{w}/diff2struct_mrtrix.txt -force "
             f"&& mrtransform {w}/5tt_T1.mif -linear {w}/diff2struct_mrtrix.txt -inverse {w}/5tt_coreg.mif -force "
             f"&& mrtransform {w}/nodes_T1.mif -linear {w}/diff2struct_mrtrix.txt -inverse {w}/nodes_coreg.mif -force",
             [f"{w}/5tt_coreg.mif", f"{w}/nodes_coreg.mif"], tool="dwiextract"),
        Step("dwi.track",
             f"5tt2gmwmi {w}/5tt_coreg.mif {w}/gmwm_seed.mif -force "
             f"&& tckgen -act {w}/5tt_coreg.mif {bt}-seed_gmwmi {w}/gmwm_seed.mif -select {cfg.n_streamlines} "
             f"{w}/wmfod_norm.mif {w}/tracks.tck -nthreads {n} -force "
             f"&& tcksift2 -act {w}/5tt_coreg.mif -out_mu {w}/sift2_mu.txt {w}/tracks.tck {w}/wmfod_norm.mif "
             f"{w}/sift2_weights.txt -nthreads {n} -force",
             [f"{w}/tracks.tck", f"{w}/sift2_weights.txt", f"{w}/sift2_mu.txt"], tool="tckgen"),
        Step("dwi.connectome",
             f"{tc} -tck_weights_in {w}/sift2_weights.txt {w}/tracks.tck {w}/nodes_coreg.mif {c}/weight.csv "
             f"-out_assignments {w}/assignments.txt "
             f"&& {tc} -tck_weights_in {w}/sift2_weights.txt -scale_length -stat_edge mean {w}/tracks.tck "
             f"{w}/nodes_coreg.mif {c}/length.csv "
             f"&& tcksample {w}/tracks.tck {w}/fa.mif {w}/fa_per_tck.csv -stat_tck mean -force "
             f"&& {tc} -scale_file {w}/fa_per_tck.csv -stat_edge mean {w}/tracks.tck {w}/nodes_coreg.mif {c}/fa.csv "
             f"&& {tc} {w}/tracks.tck {w}/nodes_coreg.mif {c}/count.csv",
             [f"{c}/weight.csv", f"{c}/length.csv", f"{c}/fa.csv", f"{c}/count.csv"], tool="tck2connectome"),
    ]
    if head:                                           # import, denoise, preproc 단계를 대신한다
        steps = head + [s for s in steps if s.name not in ("dwi.import", "dwi.denoise", "dwi.preproc")]
    return steps

"""영역 리드필드 K (전극 x 68 영역).

전극 이름과 순서는 BIDS 휴지기 .set에서 읽는다.
팀 EEG가 평균 기준이라 K도 평균 기준으로 바꾼다.
영역 평균 전에 label_sign_flip으로 법선 방향 상쇄를 막는다.
"""
from __future__ import annotations

import numpy as np

from .atlas import DK68_LABELS


def mne_region_leadfield(eeg_info_path: str, subjects_dir: str, fs_subject: str, trans: str,
                         labels=DK68_LABELS, montage: str = "GSN-HydroCel-129", spacing: str = "oct6",
                         avg_ref: bool = True):
    """개인 BEM 리드필드. K (M, R)와 채널 이름을 반환한다."""
    import mne
    raw = mne.io.read_raw(eeg_info_path, preload=False, verbose="error")
    raw.set_montage(montage, match_case=False, on_missing="ignore")
    raw.pick("eeg")
    src = mne.setup_source_space(fs_subject, spacing=spacing, subjects_dir=subjects_dir, add_dist=False, verbose="error")
    bem = mne.make_bem_solution(mne.make_bem_model(fs_subject, conductivity=(0.3, 0.006, 0.3),
                                                   subjects_dir=subjects_dir, verbose="error"), verbose="error")
    fwd = mne.make_forward_solution(raw.info, trans=trans, src=src, bem=bem, eeg=True, meg=False, verbose="error")
    fwd = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True, use_cps=True, verbose="error")
    G = fwd["sol"]["data"]
    fsrc = fwd["src"]
    ann = {l.name: l for l in mne.read_labels_from_annot(fs_subject, parc="aparc", subjects_dir=subjects_dir, verbose="error")}
    off = [0, len(fsrc[0]["vertno"])]
    K = []
    for name in labels:                                  # mne 라벨 이름과 같은 형식
        lab = ann[name]
        h = 0 if lab.hemi == "lh" else 1
        mask = np.isin(fsrc[h]["vertno"], lab.vertices)
        idx = np.where(mask)[0] + off[h]
        if len(idx) == 0:
            raise ValueError(f"{name}: 소스 꼭짓점 없음")
        flip = mne.label_sign_flip(lab, fsrc)            # 소스 공간 꼭짓점 순서와 같다
        K.append((G[:, idx] * flip[None, :]).mean(1))
    K = np.stack(K, 1)
    if avg_ref:
        K = K - K.mean(0, keepdims=True)
    return K, list(fwd["info"]["ch_names"])


def template_region_leadfield(eeg_info_path: str, assets: dict, cache_dir: str, labels=DK68_LABELS,
                              montage: str = "GSN-HydroCel-129", avg_ref: bool = True):
    """fsaverage 머리와 표준 전극 배치로 영역 리드필드를 만든다.

    모든 피험자가 같은 K를 쓴다. 채널 구성별로 한 번만 계산해 cache_dir에 저장한다.
    """
    import os
    import mne
    raw = mne.io.read_raw(eeg_info_path, preload=False, verbose="error")
    raw.set_montage(montage, match_case=False, on_missing="ignore")
    raw.pick("eeg")
    ch = list(raw.ch_names)
    cache = os.path.join(cache_dir, f"leadfield_{len(ch)}ch.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        if [str(c) for c in d["ch_names"]] == ch:
            return d["K"], ch
    src = mne.read_source_spaces(assets["src"], verbose="error")
    fwd = mne.make_forward_solution(raw.info, trans="fsaverage", src=src, bem=assets["bem"], eeg=True,
                                    meg=False, verbose="error")
    fwd = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True, use_cps=True, verbose="error")
    G, fsrc = fwd["sol"]["data"], fwd["src"]
    ann = {l.name: l for l in mne.read_labels_from_annot("fsaverage", parc="aparc",
                                                          subjects_dir=assets["subjects_dir"], verbose="error")}
    off = [0, len(fsrc[0]["vertno"])]
    K = []
    for name in labels:
        lab = ann[name]
        h = 0 if lab.hemi == "lh" else 1
        idx = np.where(np.isin(fsrc[h]["vertno"], lab.vertices))[0] + off[h]
        if len(idx) == 0:
            raise ValueError(f"{name}: 소스 꼭짓점 없음")
        K.append((G[:, idx] * mne.label_sign_flip(lab, fsrc)[None, :]).mean(1))
    K = np.stack(K, 1)
    if avg_ref:
        K = K - K.mean(0, keepdims=True)
    ch = list(fwd["info"]["ch_names"])
    os.makedirs(cache_dir, exist_ok=True)
    np.savez(cache, K=K, ch_names=np.array(ch))
    return K, ch

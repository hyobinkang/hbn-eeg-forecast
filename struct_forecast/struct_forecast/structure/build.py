"""구조 모듈 CLI.

피험자 단계: t1, dwi, prior, all
코호트 단계: cohort (모든 피험자 prior가 끝난 뒤 한 번)

    python -m struct_forecast.structure.build all --sub ID --config cfg.json
    python -m struct_forecast.structure.build cohort --config cfg.json --split <팀 레포>/runs_full/splits.json

out_dir에 다음을 쓴다.
    priors/sub-ID_prior.npz  피험자 구조 (템플릿, 편차 포함)
    template.npz             train 합의 템플릿
    split.csv                분할. 팀 splits.json을 쓰면 템플릿이 팀 train과 맞는다
    cohort_qc.csv            QC 지표와 제외 여부
    deviation.csv            global_dev와 편차 큰 노드
    manifest.csv             평가에 쓸 prior 목록
    report/                  그림과 summary.md
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from .anatomy import centroids_from_nifti, check_hemispheres
from .atlas import DK68_LABELS
from .cohort import consensus_template, deviation, edge_stats, robust_outliers, split_subjects
from .config import StructConfig
from .connectome import load_subject_matrices, qc_flags, qc_metrics, validate
from .pipeline import dwi_steps, t1_steps
from .prior import SCHEMA, StructuralPrior, finalize_weights
from .runner import run_steps


def prior_path(cfg, sub):
    return os.path.join(cfg.out_dir, "priors", f"sub-{sub}_prior.npz")


def build_prior(cfg: StructConfig, sub: str, centroids_npy=None, eeg_info=None, trans=None) -> StructuralPrior:
    w = os.path.join(cfg.work_dir, f"sub-{sub}")
    mats = load_subject_matrices(os.path.join(w, "conn"))
    errs = validate(mats, DK68_LABELS, cfg.length_max_mm)
    if errs:
        raise ValueError(f"sub-{sub} 커넥톰 검증 실패:\n  " + "\n  ".join(errs))
    W_raw = mats["weight"]
    mu_path = os.path.join(w, "sift2_mu.txt")
    mu = float(np.loadtxt(mu_path)) if os.path.exists(mu_path) else 1.0
    W_raw = W_raw * mu                         # SIFT2 mu로 피험자 간 스케일을 맞춘다

    if centroids_npy:
        C, missing = np.load(centroids_npy), []
    else:
        C, _, missing = centroids_from_nifti(os.path.join(w, "nodes_T1.nii.gz"))
    m = qc_metrics(mats, C)
    flags = qc_flags(m, cfg) + check_hemispheres(C)
    if missing:
        flags.append(f"라벨 영상에 없는 노드 {missing}")
    m.update({"sift2_mu": mu, "flags": flags, "pass": len(flags) == 0})

    K = ch = None
    if eeg_info and cfg.t1_tool == "template":           # 템플릿 리드필드. 모든 피험자 공통이고 캐시한다
        from .leadfield import template_region_leadfield
        from .template_assets import prepare
        K, ch = template_region_leadfield(eeg_info, prepare(cfg.template_path), cfg.template_path)
    elif eeg_info:
        from .leadfield import mne_region_leadfield
        if not trans or not os.path.exists(trans):
            raise FileNotFoundError(f"정합 파일이 필요합니다: {trans} (python -m struct_forecast.structure.headmodel 먼저 실행)")
        K, ch = mne_region_leadfield(eeg_info, cfg.subjects_dir, sub, trans)
    prior = StructuralPrior(
        subject=sub, labels=list(DK68_LABELS), centroids_mm=C, W_raw=W_raw,
        W=finalize_weights(W_raw, cfg.log_weights, cfg.density),
        L_mm=np.where(W_raw > 0, mats["length"], 0.0), FA=mats.get("fa"), K=K, ch_names=ch, qc=m,
        provenance={"schema": SCHEMA, "config_digest": cfg.digest(), "work_dir": w, "t1_tool": cfg.t1_tool,
                    "leadfield": "fsaverage template" if cfg.t1_tool == "template" else "individual BEM"})
    os.makedirs(os.path.dirname(prior_path(cfg, sub)), exist_ok=True)
    prior.save(prior_path(cfg, sub))
    return prior


def build_cohort(cfg: StructConfig, participants=None, split_csv=None, seed=0):
    files = sorted(glob.glob(os.path.join(cfg.out_dir, "priors", "sub-*_prior.npz")))
    if not files:
        raise FileNotFoundError("prior 파일이 없습니다: 피험자 단계를 먼저 실행")
    priors = [StructuralPrior.load(f) for f in files]
    for p in priors:                                    # 반구 점검은 현재 기준으로 다시 한다
        flags = [x for x in p.qc.get("flags", []) if "반구" not in x and "좌우" not in x]
        p.qc["flags"] = flags + check_hemispheres(p.centroids_mm)
        p.qc["pass"] = len(p.qc["flags"]) == 0
    subs = [p.subject for p in priors]
    meta = pd.read_csv(participants) if participants else pd.DataFrame({"participant_id": subs})
    meta["participant_id"] = meta["participant_id"].astype(str).str.replace("sub-", "", regex=False)
    site = meta.set_index("participant_id").reindex(subs).get("site")

    # QC: 개별 플래그와 코호트 이상치
    qc = pd.DataFrame([{"subject": p.subject, **{k: v for k, v in p.qc.items() if k != "flags"},
                        "flags": "; ".join(p.qc.get("flags", []))} for p in priors])
    keys = [k for k in ("density", "total_weight", "mean_length_mm", "sift2_mu", "len_dist_r") if k in qc]
    min_n = int(cfg.extra.get("min_outlier_n", 20))
    if keys and len(qc) >= min_n:                       # 표본이 작으면 MAD 기준이 불안정해서 건너뛴다
        out = robust_outliers({k: qc[k].values for k in keys}, cfg.qc_outlier_z)
        qc["outlier"] = np.any(np.stack([out[k] for k in keys]), 0)
        qc["outlier_metrics"] = [",".join(k for k in keys if out[k][i]) for i in range(len(qc))]
    else:
        qc["outlier"] = False
        qc["outlier_metrics"] = ""
        print(f"  (피험자 {len(qc)}명 < {min_n}: 코호트 이상치 판정 생략, 개별 QC만 적용)")
    qc["include"] = qc["pass"].astype(bool) & ~qc["outlier"]

    # 분할: 포함 피험자만. 분할 파일이 있으면 그대로 쓴다
    inc = qc.loc[qc.include, "subject"].tolist()
    if split_csv and split_csv.endswith(".json"):        # 팀 splits.json (sub- 접두어 포함)
        sj = json.load(open(split_csv))
        sp = {s.replace("sub-", ""): k for k in ("train", "val", "test") for s in sj.get(k, [])}
        sp = {s: v for s, v in sp.items() if s in set(inc)}   # QC를 통과한 피험자만
    elif split_csv and os.path.exists(split_csv):
        sp = pd.read_csv(split_csv, dtype={"subject": str}).set_index("subject")["split"].to_dict()
    else:
        sp = split_subjects(inc, None if site is None else site.reindex(inc).fillna("NA").values, seed=seed)
    train = [p for p in priors if sp.get(p.subject) == "train"]
    for r in qc[~qc.include].itertuples():
        print(f"  제외 sub-{r.subject}: {r.flags or ''} {('이상치: ' + r.outlier_metrics) if r.outlier else ''}")
    if len(train) < 3:
        raise ValueError(f"train 피험자 {len(train)}명: 템플릿을 만들 수 없습니다 "
                         f"(분할상 train {sum(v == 'train' for v in sp.values())}명, QC 포함 {len(inc)}명)")

    W_t, L_t, keep = consensus_template([p.W_raw for p in train], [p.L_mm for p in train], cfg.consensus_frac, cfg.log_weights)
    mu, sd = edge_stats([p.W_raw for p in train], keep, cfg.log_weights)
    np.savez_compressed(os.path.join(cfg.out_dir, "template.npz"), W_template=W_t, L_template_mm=L_t, keep=keep,
                        edge_mu=mu, edge_sd=sd, labels=np.array(DK68_LABELS), n_train=len(train),
                        train_subjects=np.array([p.subject for p in train]))

    dev_rows = []
    for p, f in zip(priors, files):
        z, node, g = deviation(p.W_raw, mu, sd, keep, cfg.log_weights)
        p.W_template, p.L_template_mm, p.edge_z, p.node_dev, p.global_dev = W_t, L_t, z, node, g
        p.provenance["split"] = sp.get(p.subject, "excluded")
        p.save(f)
        top = np.argsort(-node)[:5]
        dev_rows.append({"subject": p.subject, "split": sp.get(p.subject, "excluded"), "global_dev": g,
                         "top_dev_nodes": ";".join(DK68_LABELS[i] for i in top)})
    dev = pd.DataFrame(dev_rows)
    if site is not None:
        dev["site"] = site.reindex(dev.subject).values
    pd.DataFrame({"subject": list(sp), "split": list(sp.values())}).to_csv(os.path.join(cfg.out_dir, "split.csv"), index=False)
    qc.to_csv(os.path.join(cfg.out_dir, "cohort_qc.csv"), index=False)
    dev.to_csv(os.path.join(cfg.out_dir, "deviation.csv"), index=False)
    man = dev[dev.split != "excluded"].assign(prior=lambda d: [os.path.abspath(prior_path(cfg, s)) for s in d.subject])
    man[["subject", "split", "prior", "global_dev"] + (["site"] if "site" in man else [])].to_csv(
        os.path.join(cfg.out_dir, "manifest.csv"), index=False)
    from .report import cohort_report
    cohort_report(cfg.out_dir, priors, qc, dev, W_t, keep)
    return qc, dev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["t1", "dwi", "prior", "all", "cohort"])
    ap.add_argument("--sub")
    ap.add_argument("--config", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--centroids", default=None, help="(68,3) mm .npy로 중심 좌표 지정 (nibabel 없이)")
    ap.add_argument("--eeg-info", default=None, help="리드필드용 원시 EEG (전극 이름/배치)")
    ap.add_argument("--trans", default=None)
    ap.add_argument("--participants", default=None, help="participant_id, site 열")
    ap.add_argument("--split", default=None, help="분할 재사용: split.csv 또는 팀 EEG 레포 runs_full/splits.json (권장)")
    a = ap.parse_args()
    cfg = StructConfig.load(a.config) if a.config else StructConfig()
    os.makedirs(cfg.out_dir, exist_ok=True)
    if a.stage == "cohort":
        qc, dev = build_cohort(cfg, a.participants, a.split)
        print(f"포함 {int(qc.include.sum())}/{len(qc)}명, global_dev 중앙값 {dev.global_dev.median():.3f} -> {cfg.out_dir}")
        return
    if not a.sub:
        ap.error("--sub 필요")
    log = os.path.join(cfg.work_dir, f"sub-{a.sub}", "pipeline.log")
    steps = []
    if a.stage in ("t1", "all"):
        steps += t1_steps(cfg, a.sub)
    if a.stage in ("dwi", "all"):
        steps += dwi_steps(cfg, a.sub)
    if steps:
        rep = run_steps(steps, log, dry_run=a.dry_run, force=a.force)
        print(json.dumps(rep, ensure_ascii=False, indent=1))
    if a.stage in ("prior", "all") and not a.dry_run:
        p = build_prior(cfg, a.sub, a.centroids, a.eeg_info, a.trans)
        print(f"sub-{a.sub}: QC {'통과' if p.qc['pass'] else '플래그'} {p.qc['flags']} -> {prior_path(cfg, a.sub)}")


if __name__ == "__main__":
    main()

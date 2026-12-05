"""학습 + 평가.

    python -m src.train --config configs/default.yaml                     # EEG-only (spatial: none)
    python -m src.train --config configs/default.yaml --spatial learned   # 공간 섞기 학습형 대조군

결과: runs/<이름>/
    splits.json     사람 단위 분할 (모든 실험이 같은 분할을 써야 공정)
    best.pt         가장 좋은 체크포인트
    log.csv         epoch별 점수
    metrics.json    test 점수: 모델 vs baseline, 미래 칸별, 눈 뜸/감음별
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.baselines import VAR, persistence, zero
from src.config import load_config
from src.data import make_windows_dataset, subject_split
from src.model import build_model


def get_split(cfg, run_dir):
    """분할 파일이 runs/ 에 있으면 재사용 → 모든 실험이 같은 사람 분할을 씀."""
    shared = Path(cfg["paths"]["runs_root"]) / "splits.json"
    if shared.exists():
        split = json.loads(shared.read_text())
        if not (split.get("train") and split.get("val") and split.get("test")):
            raise SystemExit(f"{shared} 의 분할이 비어 있어요. 파일을 지우고 다시 실행하세요.")
    else:
        shared.parent.mkdir(parents=True, exist_ok=True)
        s = cfg["split"]
        root = cfg["paths"].get("prep_npy") if cfg["windows"].get("lazy") else cfg["paths"]["prep_root"]
        split = subject_split(root, s["val_frac"], s["test_frac"], s["seed"], shared,
                              max_bads=s.get("max_bad_channels"),
                              subjects_file=s.get("subjects_file"))
    (run_dir / "splits.json").write_text(json.dumps(split, indent=1))
    return split


@torch.no_grad()
def evaluate(predict_fn, loader, device, horizon):
    """전체 MSE, 미래 칸별 MSE, 조건(눈 뜸/감음)별 MSE."""
    se_step = torch.zeros(horizon, dtype=torch.float64)
    se_cond, n_cond = torch.zeros(2, dtype=torch.float64), torch.zeros(2, dtype=torch.float64)
    n = 0
    for x, y, c in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        err = (predict_fn(x).float() - y) ** 2                 # (B, H, N)
        se_step += err.mean(2).sum(0).double().cpu()
        per = err.mean((1, 2)).double().cpu()
        for k in (0, 1):
            se_cond[k] += per[c == k].sum()
            n_cond[k] += (c == k).sum()
        n += x.shape[0]
    step = (se_step / n).numpy()
    return {"mse": float(step.mean()), "mse_per_step": step.round(5).tolist(),
            "mse_eyes_open": float(se_cond[0] / max(n_cond[0], 1)),
            "mse_eyes_closed": float(se_cond[1] / max(n_cond[1], 1))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--spatial", help="none | learned | gcn (설정 파일 값 덮어쓰기)")
    ap.add_argument("--name", help="실험 이름 (기본: spatial 값, --seed가 있으면 spatial-s시드)")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--seed", type=int, help="반복 실행용 랜덤 시드 (설정 파일 값 덮어쓰기)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.spatial:
        cfg["model"]["spatial"] = args.spatial
    if args.epochs:
        cfg["train"]["max_epochs"] = args.epochs
    if args.seed is not None:
        cfg["train"]["seed"] = args.seed
    if cfg["model"]["spatial"] == "gcn":
        raise SystemExit("gcn은 뇌 영역 단위 신호 + A_p가 필요해요 (source imaging 이후).")
    tc = cfg["train"]
    torch.manual_seed(tc["seed"])
    np.random.seed(tc["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    default_name = cfg["model"]["spatial"] + (f"-s{args.seed}" if args.seed is not None else "")
    run_dir = Path(cfg["paths"]["runs_root"]) / (args.name or default_name)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False))
    split = get_split(cfg, run_dir)
    print(f"device={device}  사람 수 train {len(split['train'])} / val {len(split['val'])} / test {len(split['test'])}")

    prep = cfg["paths"].get("prep_npy") if cfg["windows"].get("lazy") else cfg["paths"]["prep_root"]
    t0 = time.time()
    train_ds = make_windows_dataset(prep, split["train"], cfg, tc["max_train_windows"], tc["seed"])
    val_ds = make_windows_dataset(prep, split["val"], cfg)
    test_ds = make_windows_dataset(prep, split["test"], cfg)
    N, H = train_ds.n_channels, train_ds.future
    print(f"창 수 train {len(train_ds)} / val {len(val_ds)} / test {len(test_ds)}  "
          f"(입력 {train_ds.past}칸 → 미래 {H}칸, 노드 {N}개)  로딩 {time.time() - t0:.0f}초")

    kw = dict(batch_size=tc["batch_size"], num_workers=tc["num_workers"], pin_memory=device == "cuda")
    train_dl = DataLoader(train_ds, shuffle=True, drop_last=True, **kw)
    val_dl = DataLoader(val_ds, **kw)
    test_dl = DataLoader(test_ds, **kw)

    model = build_model(cfg, N, H).to(device)
    n_param = sum(p.numel() for p in model.parameters())
    print(f"모델 파라미터 {n_param:,}개  spatial={cfg['model']['spatial']}")
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    use_amp = tc["amp"] and device == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)

    # 진짜 넘어야 할 기준 = VAR. (persistence는 진동하는 뇌파에선 '0 예측'보다도 나쁠 수 있음)
    b = cfg["baselines"]
    var = VAR(b["var_order"], b["var_ridge"]).fit(train_ds, b["var_fit_windows"])
    base_val = evaluate(lambda x: var.predict(x, H), val_dl, device, H)["mse"]
    pers_val = evaluate(lambda x: persistence(x, H), val_dl, device, H)["mse"]
    print(f"[val] VAR({b['var_order']}) MSE {base_val:.4f}   persistence MSE {pers_val:.4f}")

    best, bad_epochs = float("inf"), 0
    with open(run_dir / "log.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["epoch", "train_mse", "val_mse", "val_skill_vs_var", "lr", "sec"])
        for ep in range(1, tc["max_epochs"] + 1):
            t0 = time.time()
            model.train()
            tot, cnt = 0.0, 0
            for x, y, _ in train_dl:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.autocast(device_type=device, enabled=use_amp):
                    loss = torch.nn.functional.mse_loss(model(x).float(), y)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                tot += loss.item() * x.shape[0]
                cnt += x.shape[0]
            model.eval()
            val = evaluate(model, val_dl, device, H)["mse"]
            sched.step(val)
            skill = 1 - val / base_val
            lr = opt.param_groups[0]["lr"]
            log.writerow([ep, round(tot / cnt, 5), round(val, 5), round(skill, 4), lr, round(time.time() - t0, 1)])
            f.flush()
            mark = ""
            if val < best:
                best, bad_epochs, mark = val, 0, " *"
                torch.save({"model": model.state_dict(), "cfg": cfg, "n_nodes": N, "horizon": H,
                            "ch_names": train_ds.ch_names}, run_dir / "best.pt")
            else:
                bad_epochs += 1
            print(f"epoch {ep:3d}  train {tot / cnt:.4f}  val {val:.4f}  "
                  f"(VAR 대비 {skill * 100:+.1f}%)  {time.time() - t0:.0f}s{mark}")
            if bad_epochs >= tc["patience"]:
                print("조기 종료")
                break

    # ===== test 평가: 모델 vs baseline (모두 같은 test 창) =====
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=False)["model"])
    model.eval()
    results = {
        "model": evaluate(model, test_dl, device, H),
        "persistence": evaluate(lambda x: persistence(x, H), test_dl, device, H),
        "zero": evaluate(lambda x: zero(x, H), test_dl, device, H),
        f"var{b['var_order']}": evaluate(lambda x: var.predict(x, H), test_dl, device, H),
    }
    ref = results[f"var{b['var_order']}"]["mse"]
    print("\n[test] MSE (낮을수록 좋음, z-score 단위. 0 예측 = 약 1.0)")
    for k, v in results.items():
        v["skill_vs_var"] = 1 - v["mse"] / ref
        print(f"  {k:12s} {v['mse']:.4f}   VAR 대비 {v['skill_vs_var'] * 100:+6.1f}%   "
              f"눈 뜸 {v['mse_eyes_open']:.4f} / 눈 감음 {v['mse_eyes_closed']:.4f}")
    (run_dir / "metrics.json").write_text(json.dumps(
        {"n_params": n_param, "n_test_windows": len(test_ds), "results": results}, indent=1))
    print(f"\n저장: {run_dir}")


if __name__ == "__main__":
    main()

"""보고서 갱신용: 지금까지의 결과 파일을 한 화면으로 요약 출력."""
import json
from pathlib import Path

R = Path("runs_task")
def load(p):
    p = R / p / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None

for f in ("task_exclude.txt", "rest_exclude.txt"):
    p = Path("data_lists") / f
    n = [l for l in p.read_text().splitlines() if l.strip() and not l.startswith("#")] if p.exists() else None
    print(f"{f}: {'없음' if n is None else str(len(n)) + '명'}", "" if not n else " ".join(x.split()[0][4:] for x in n[:12]))

m = load("baselines")
if m:
    print(f"\n[기준선] {m['n_subjects']}명, 에포크 {m['n_epochs_total']}, 제외 에포크 {m['n_rejected_total']}")
    for k, v in m["baselines"].items():
        print(f"  {k:12s} mean {v['r2_mean']:.3f} sd {v['r2_std']:.3f} med {v['r2_median']:.3f} >0 {v['frac_subjects_beating_zero']:.2f}")
    for k in ("persistence", "erp_loo", "ar10_60s", "var10_60s"):
        if k in m["baselines"]:
            print(f"  steps5 {k}:", [round(x, 4) for x in m["baselines"][k]["r2_per_step_mean"][::5]])
idx = [0, 4, 14, 24, 39, 54, 74]
for name in ("ar_residual-none", "ar_residual-none-eyes_open", "plain-none", "ar_residual-none-clean", "plain-none-clean"):
    m = load(name)
    if m:
        print(f"\n[{name}] {m['n_subjects']}명  train창 {m.get('train_windows')}  val {m.get('val_mse')} / AR {m.get('val_ar_mse')}")
        for k, v in m["methods"].items():
            print(f"  {k:8s} mean {v['r2_mean']:.3f} sd {v['r2_std']:.3f} med {v['r2_median']:.3f}  steps {[round(v['r2_per_step_mean'][i], 3) for i in idx]}")
        d = m["model_minus_ar"]; print(f"  model-ar {d['mean']:+.4f} sd {d['std']:.4f} better {d['frac_subjects_model_better']:.2f}")
m = load("linear-all")
if m:
    print(f"\n[linear-all] {m['n_subjects']}명  train창 {m['train_windows']}")
    for k, v in m["methods"].items():
        print(f"  {k:14s} mean {v['r2_mean']:.3f} sd {v['r2_std']:.3f} med {v['r2_median']:.3f}  steps {[round(v['r2_per_step_mean'][i], 3) for i in idx]}")

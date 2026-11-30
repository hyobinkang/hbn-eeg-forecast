"""시각화를 모두 만들고 index.html로 묶는다.

구조: structure_cohort.png, structure_sub-ID.png
평가: eval_1_methods.png, eval_2_per_step.png, eval_3_paired_personalization.png,
      eval_4_localization_gain.png, eval_sub-ID.png
피험자는 global_dev 순으로 고르게 뽑는다. 입력이 없는 단계는 건너뛴다.

사용: python -m struct_forecast.viz.make_report --struct-out struct_out --eval-dir eval_task --out viz_out
"""
from __future__ import annotations

import argparse
import glob
import html
import os

import pandas as pd

from . import eval_figs, structure_figs


def pick_subjects(eval_dir, struct_out, n):
    if eval_dir and os.path.exists(os.path.join(eval_dir, "results.csv")):
        df = pd.read_csv(os.path.join(eval_dir, "results.csv"), dtype={"subject": str})
        gd = df.groupby("subject").global_dev.first().sort_values()
        idx = sorted({int(round(i * (len(gd) - 1) / max(n - 1, 1))) for i in range(n)}) if len(gd) else []
        return [gd.index[i] for i in idx]
    if struct_out and os.path.exists(os.path.join(struct_out, "deviation.csv")):
        dv = pd.read_csv(os.path.join(struct_out, "deviation.csv"), dtype={"subject": str}).sort_values("global_dev")
        idx = sorted({int(round(i * (len(dv) - 1) / max(n - 1, 1))) for i in range(n)}) if len(dv) else []
        return [dv.subject.iloc[i] for i in idx]
    files = sorted(glob.glob(os.path.join(struct_out or "", "priors", "sub-*_prior.npz")))[:n]
    return [os.path.basename(f)[4:-10] for f in files]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--struct-out", default="struct_out")
    ap.add_argument("--eval-dir", default="eval_task")
    ap.add_argument("--trans-dir", default=None)
    ap.add_argument("--out", default="viz_out")
    ap.add_argument("--n-subjects", type=int, default=6)
    ap.add_argument("--subjects", default=None, help="쉼표로 직접 지정 (sub- 없이)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sections = []

    def run(title, fn, *args):
        try:
            r = fn(*args)
            paths = r if isinstance(r, list) else [r]
            sections.append((title, paths, None))
            print(f"[ok] {title}")
        except FileNotFoundError as e:
            sections.append((title, [], f"입력 없음: {e.filename or e}"))
            print(f"- {title}: 입력 없음")
        except Exception as e:
            sections.append((title, [], f"오류: {e!r}"))
            print(f"[error] {title}: {e!r}")

    run("구조: 코호트", structure_figs.cohort_figure, a.struct_out, os.path.join(a.out, "structure_cohort.png"), a.trans_dir)
    run("평가: 전체 요약", eval_figs.summary_figures, a.eval_dir, a.out)
    subs = a.subjects.split(",") if a.subjects else pick_subjects(a.eval_dir, a.struct_out, a.n_subjects)
    for s in subs:
        s = s.replace("sub-", "")
        run(f"구조: sub-{s}", structure_figs.subject_figure,
            os.path.join(a.struct_out, "priors", f"sub-{s}_prior.npz"), os.path.join(a.out, f"structure_sub-{s}.png"))
        ex = os.path.join(a.eval_dir, "examples", f"sub-{s}.npz")
        if os.path.exists(ex):
            run(f"평가: sub-{s}", eval_figs.subject_figure, ex, os.path.join(a.out, f"eval_sub-{s}.png"))

    parts = ["<html><head><meta charset='utf-8'><title>struct_forecast 결과</title>",
             "<style>body{font-family:sans-serif;max-width:1400px;margin:auto}img{max-width:100%;border:1px solid #ddd;margin:6px 0}"
             "h2{border-bottom:1px solid #ccc}</style></head><body><h1>struct_forecast 결과</h1>"]
    for title, paths, note in sections:
        parts.append(f"<h2>{html.escape(title)}</h2>")
        if note:
            parts.append(f"<p style='color:#a00'>{html.escape(note)}</p>")
        for p in paths:
            parts.append(f"<img src='{html.escape(os.path.relpath(p, a.out))}'>")
    summ = os.path.join(a.eval_dir, "summary.md")
    if os.path.exists(summ):
        parts.append("<h2>summary.md</h2><pre>" + html.escape(open(summ).read()) + "</pre>")
    parts.append("</body></html>")
    open(os.path.join(a.out, "index.html"), "w").write("\n".join(parts))
    print(f"-> {os.path.join(a.out, 'index.html')}")


if __name__ == "__main__":
    main()

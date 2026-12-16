# 3D 피질 표면 전파 GIF

from __future__ import annotations

import argparse
import os

import numpy as np

from ..dynamics.propagation import FS_SIM
from ..structure.prior import StructuralPrior
from .propagation_movie import lobe_of, simulate


# fsaverage 경로
def fsaverage_dir(subjects_dir=None):
    import mne
    if subjects_dir:
        return subjects_dir
    p = mne.datasets.fetch_fsaverage(verbose=False)
    return os.path.dirname(str(p))


# 피질 표면과 정점별 영역 읽기
def load_surface(subjects_dir, surf):
    import mne
    out = {}
    for h in ("lh", "rh"):
        rr, tris = mne.read_surface(os.path.join(subjects_dir, "fsaverage", "surf", f"{h}.{surf}"))
        out[h] = {"rr": rr, "tris": tris}
    labels = mne.read_labels_from_annot("fsaverage", parc="aparc", subjects_dir=subjects_dir, verbose=False)
    return out, labels


# 3D 전파 GIF 생성
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prior", required=True)
    ap.add_argument("--out", required=True, help=".gif")
    ap.add_argument("--cond", default="own", help="own, shuffled, none, template 중 하나")
    ap.add_argument("--entry", default="pericalcarine", help="진입 영역 이름(양반구) 또는 occipital")
    ap.add_argument("--entry-delay-ms", type=float, default=60.0)
    ap.add_argument("--v", type=float, default=7.0)
    ap.add_argument("--tau", type=float, default=0.075)
    ap.add_argument("--gain", type=float, default=0.86)
    ap.add_argument("--f-local", type=float, default=0.0)
    ap.add_argument("--ms", type=float, default=300.0)
    ap.add_argument("--step-ms", type=float, default=4.0)
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--log-range", type=float, default=2.0, help="밝기 로그 범위(자릿수). 2면 최대의 1% 미만은 회색")
    ap.add_argument("--smooth", type=int, default=8, help="표면 평활 반복 횟수 (0이면 영역별 단색)")
    ap.add_argument("--surf", default="inflated", choices=["inflated", "pial", "white"])
    ap.add_argument("--subjects-dir", default=None, help="fsaverage가 있는 폴더. 없으면 mne가 내려받은 위치")
    ap.add_argument("--size", default="1500,520", help="가로,세로 픽셀")
    a = ap.parse_args()

    import pyvista as pv
    if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        try:
            pv.start_xvfb()
        except Exception as e:
            print(f"! 화면이 없고 xvfb도 못 띄움 ({e}). sudo apt install -y xvfb libgl1 후 다시 실행")
    pv.OFF_SCREEN = True

    pr = StructuralPrior.load(a.prior)
    labs = list(pr.labels)
    entry = ([i for i, l in enumerate(labs) if lobe_of(l) == "occipital"] if a.entry == "occipital"
             else [i for i, l in enumerate(labs) if l.rsplit("-", 1)[0] == a.entry])
    if not entry:
        raise SystemExit(f"[error] 진입 영역 '{a.entry}' 없음")
    view = pr.view(a.cond)
    X = simulate(view, entry, a.v, a.tau, a.gain if a.cond != "none" else 0.0, a.f_local, a.ms, a.entry_delay_ms)
    A = np.abs(X)
    bright = np.clip(1 + np.log10(A / (A.max() or 1.0) + 1e-12) / a.log_range, 0, 1)
    step = max(1, int(round(a.step_ms / 1000 * FS_SIM)))
    frames = np.arange(0, len(X), step)

    sd = fsaverage_dir(a.subjects_dir)
    surf, labels = load_surface(sd, a.surf)
    idx = {l: i for i, l in enumerate(labs)}
    vert_region = {h: -np.ones(len(surf[h]["rr"]), int) for h in ("lh", "rh")}
    for lab in labels:
        if lab.name in idx and lab.hemi in vert_region:
            vert_region[lab.hemi][lab.vertices] = idx[lab.name]
    if all((vert_region[h] < 0).all() for h in vert_region):
        raise SystemExit("[error] fsaverage aparc 라벨과 prior 라벨이 하나도 안 맞음")

    import scipy.sparse as sp
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list(
        "act", ["#d9d9d9", "#fde0c5", "#fdae6b", "#f16913", "#d7301f", "#7f0000"])

    # 표면 평활 연산자 생성
    def smoother(tris, n):
        e = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
        A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
        A = ((A + A.T) > 0).astype(float) + sp.eye(n)
        return sp.diags(1.0 / np.asarray(A.sum(1)).ravel()) @ A
    S = {h: smoother(surf[h]["tris"], len(surf[h]["rr"])) for h in ("lh", "rh")}

    meshes = {}
    for h, shift in (("lh", -1.0), ("rh", 1.0)):
        rr = surf[h]["rr"].copy()
        if a.surf == "inflated":
            rr[:, 0] += shift * (np.abs(rr[:, 0]).max() * 0.55)
        faces = np.hstack([np.full((len(surf[h]["tris"]), 1), 3), surf[h]["tris"]]).ravel()
        m = pv.PolyData(rr, faces)
        m.point_data["act"] = np.zeros(len(rr))
        meshes[h] = m

    W, H = [int(x) for x in a.size.split(",")]
    pl = pv.Plotter(shape=(1, 3), off_screen=True, window_size=(W, H), border=False)
    kw = dict(scalars="act", cmap=cmap, clim=[0.0, 1.0], show_scalar_bar=False,
              smooth_shading=True, ambient=0.25, diffuse=0.8, specular=0.1)
    panels = [(0, ("lh", "rh"), (0, -1, 0), "from behind"), (1, ("lh",), (-1, 0, 0), "left, outside"),
              (2, ("lh",), (1, 0, 0), "left, inside (V1)")]
    for col, hemis, d, title in panels:
        pl.subplot(0, col)
        for h in hemis:
            pl.add_mesh(meshes[h], **kw)
        c = np.vstack([meshes[h].points for h in hemis])
        ctr = (c.max(0) + c.min(0)) / 2
        r = float(np.linalg.norm(c.max(0) - c.min(0)))
        pl.camera_position = [tuple(ctr + 2.2 * r * np.asarray(d, float)), tuple(ctr), (0, 0, 1)]
        pl.camera.view_angle = 22
        pl.add_text(title, position="lower_edge", font_size=10, color="black")
        pl.set_background("white")
    pl.subplot(0, 2)
    pl.add_text("gray = no activity   orange -> dark red = stronger (log scale)",
                position="upper_right", font_size=7, color="#444444")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    pl.open_gif(a.out, fps=a.fps)
    t_ms = np.arange(len(X)) / FS_SIM * 1000
    for k, t in enumerate(frames):
        for h in ("lh", "rh"):
            vr = vert_region[h]
            v = np.zeros(len(vr))
            ok = vr >= 0
            v[ok] = bright[t, vr[ok]]
            for _ in range(a.smooth):
                v = S[h] @ v
            meshes[h].point_data["act"][:] = v
        pl.subplot(0, 0)
        pl.add_text(f"t = {t_ms[t]:3.0f} ms", position="upper_left", font_size=16, color="black", name="clock")
        pl.add_text(f"{pr.subject} [{a.cond}]  entry {a.entry} at {a.entry_delay_ms:.0f} ms, v = {a.v:g} m/s",
                    position=(10, H - 70), font_size=7, color="#444444", name="info")
        pl.write_frame()
        print(f"  프레임 {k + 1}/{len(frames)}", end="\r", flush=True)
    pl.close()
    print(f"\n-> {a.out}  (모델 시뮬레이션: 이 사람의 dwi 연결로 계산한 값이며 측정값이 아님)")


if __name__ == "__main__":
    main()

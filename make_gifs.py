"""Render the README animations into docs/.

    python make_gifs.py

docs/dense_orbit.gif     virtual camera swinging around out_dense.ply (phase 3 output)
docs/camera_gluing.gif   re-runs phase 2 and shows cameras + sparse cloud after every step
"""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import corresp
import phase2
from phase1 import load_K, load_keypoints, load_view_image
from phase3 import render_point_cloud_view
from view_ply import read_ply_points

HERE = Path(__file__).resolve().parent
SCENE = HERE / "data" / "scene_1"
DOCS = HERE / "docs"


def save_gif(frames_bgr, path, durations_ms, width, n_colors=256):
    """Downscale the BGR frames, quantize them to one shared palette and write a looping GIF."""
    h, w = frames_bgr[0].shape[:2]
    size = (width, round(h * width / w))
    imgs = [Image.fromarray(cv2.cvtColor(cv2.resize(f, size, interpolation=cv2.INTER_AREA),
                                         cv2.COLOR_BGR2RGB)) for f in frames_bgr]
    palette = imgs[-1].quantize(n_colors, method=Image.Quantize.MAXCOVERAGE)
    imgs = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in imgs]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=durations_ms, loop=0, optimize=True)
    print(f"Saved {path.name} ({path.stat().st_size / 1e6:.1f} MB)")


def dense_orbit(n_frames=20):
    pts, colors = read_ply_points(SCENE / "out_dense.ply")
    X, colors = pts.T.astype(float), colors.T
    center = np.median(X, axis=1)
    frames = []
    for s in 0.6 - 0.4 * np.cos(np.linspace(0, np.pi, n_frames)):  # ease in/out at the turning points
        offset = (1 - s) * np.array([-1.6, -0.65, -3.5]) + s * np.array([2.4, -0.55, -3.7])
        frames.append(render_point_cloud_view(X, colors, cam_pos=center + offset,
                                              look_at=center, fov_deg=46.0))
    frames += frames[-2:0:-1]  # there and back
    save_gif(frames, DOCS / "dense_orbit.gif", 100, width=600)


def camera_gluing(n=12):
    """Same steps and default parameters as phase2.main(), recording the state after each camera."""
    rng = np.random.default_rng(0)
    thr = np.deg2rad(1.0)
    K = load_K(SCENE)
    ids = [phase2.view_id(i) for i in range(n)]
    u_px = [load_keypoints(v, SCENE) for v in ids]
    imgs = [load_view_image(v, SCENE) for v in ids]
    corr = corresp.Corresp(n)
    corr.verbose = 0
    phase2.load_all_pairs(corr, n, SCENE)

    P, R, t = [None] * n, [None] * n, [None] * n
    P[0], P[1], R[1], t[1], X, col = phase2.init_first_pair(corr, K, u_px, imgs, 0, 1, 2.0, rng, thr)
    R[0], t[0] = np.eye(3), np.zeros(3)
    states = [([0, 1], X.shape[1])]
    while len(states[-1][0]) < n:
        X, col = phase2.glue_new_camera(corr, K, u_px, imgs, X, col, P, R, t, 3.0, 2.0, thr, rng)
        # the cloud is append-only, so a point count is enough to restore each step
        states.append(([i for i in range(n) if R[i] is not None], X.shape[1]))

    Xe = X[:3] / X[3]
    centers = np.array([-Ri.T @ ti for Ri, ti in zip(R, t)])
    mid = 0.5 * (np.median(Xe, axis=1) + centers.mean(axis=0))
    frames = []
    for sel, count in states:
        img = render_point_cloud_view(
            Xe[:, :count], col[:, :count], cam_pos=mid + np.array([3.6, -4.6, -5.6]),
            look_at=mid + np.array([-0.1, 0.0, 0.3]), fov_deg=50.0, point_radius=2,
            cameras=(sel, [R[i] for i in sel], [t[i] for i in sel], (0, 1)))
        cv2.putText(img, f"{len(sel)} cameras, {count:,} points", (40, 1050),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.6, (40, 40, 40), 3, cv2.LINE_AA)
        frames.append(img)
    save_gif(frames, DOCS / "camera_gluing.gif", [900] * (len(frames) - 1) + [3000], width=800)


if __name__ == "__main__":
    DOCS.mkdir(exist_ok=True)
    dense_orbit()
    camera_gluing()

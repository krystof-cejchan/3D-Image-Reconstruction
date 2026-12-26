"""
Term project phase 1: calibrated epipolar geometry (slides 3-14).
Slide numbers in comments = numbers printed in the footer of term-project-slides.pdf.

RANSAC over E (p5 5-point solver), chirality-constrained (R, t), needle map + epipolar
lines.

    python phase1.py 01 02
    python phase1.py 01 02 --scene-dir data/scene_1 --theta 2 --seed 0 --no-show
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import p5  

from toolbox_tp import e2p, EutoRt, err_F_sampson

SAMPLE_SIZE = 5
P_SUCCESS = 0.99
MAX_ITER = 20_000


def find_file(scene_dir, *candidates):
    """K.txt sits at scene_dir's root, u_/m_ under scene_dir/corresp - check both."""
    for subdir in ("", "corresp"):
        for name in candidates:
            path = scene_dir / subdir / name
            if path.exists():
                return path
    raise FileNotFoundError(f"none of {candidates} found under {scene_dir} (or its corresp/)")


def load_K(scene_dir):
    return np.loadtxt(find_file(scene_dir, "K.txt"))


def load_keypoints(view_id, scene_dir):
    return np.loadtxt(find_file(scene_dir, f"u_{view_id}.txt")).T


def load_correspondences(view_a, view_b, scene_dir):
    # u_<id>.txt = keypoints, m_<a>_<b>.txt = 0-based index pairs into them (slide 5)
    u_a = load_keypoints(view_a, scene_dir)
    u_b = load_keypoints(view_b, scene_dir)
    idx = np.loadtxt(find_file(scene_dir, f"m_{view_a}_{view_b}.txt"), dtype=int).reshape(-1, 2)
    return u_a[:, idx[:, 0]], u_b[:, idx[:, 1]]


def ransac_essential(pts1, pts2, K, theta, rng, max_iter=MAX_ITER, p=P_SUCCESS):
    """pts1, pts2: 2xN pixel correspondences. Returns E, R, t, inlier_mask, support
    for the best hypothesis (slides 6-11)."""
    n = pts1.shape[1]
    Kinv = np.linalg.inv(K)
    # x' = K^-1 x (slide 6): normalized coordinates, so the 5-point solver and
    # y'^T E x' = 0 both work in a calibration-free frame
    x1n = Kinv @ e2p(pts1)
    x2n = Kinv @ e2p(pts2)
    u1h, u2h = e2p(pts1), e2p(pts2)

    best_support = -1.0
    best = None
    n_max = np.inf
    k = 0
    while k < max_iter:
        k += 1
        # RANSAC iteration from slide 7: sample 5, estimate E, decompose, chirality, support
        idx = rng.choice(n, SAMPLE_SIZE, replace=False)
        for E in p5.p5gb(x1n[:, idx], x2n[:, idx]):  # 5-point algorithm (slide 8); up to 10 E's per sample, score them all
            R, t = EutoRt(E, x1n[:, idx], x2n[:, idx])  # SVD decomposition + chirality, slides 9-10
            if isinstance(R, list):  # [] = no chirality-consistent decomposition, skip
                continue
            F = Kinv.T @ E @ Kinv  # F = K^-T E K^-1 (slide 11): back to pixel coordinates for scoring
            err2 = err_F_sampson(F, u1h, u2h)  # squared Sampson error (slide 11)
            inliers = err2 < theta ** 2  # RANSAC support: s_i = 1 if err^2 <= theta^2 (slide 11)
            support = float(inliers.sum())
            if support > best_support:
                best_support = support
                best = (E, R, t, inliers)
                # adaptive RANSAC stopping rule, N_max = log(1-P)/log(1-w^n) - a
                # general RANSAC formula (not specific to these slides), same one
                # used in task0-2.py/task0-4.py
                w = support / n
                w_n = w ** SAMPLE_SIZE
                if w_n <= 0.0:
                    n_max = np.inf  # w_n == 0 keeps it going, don't let a bad first sample stop us
                elif w_n >= 1.0:
                    n_max = 0.0
                else:
                    # log1p, not log(1 - w_n): 1 - w_n rounds to 1.0 for small w_n and
                    # divides by zero
                    n_max = np.log(1.0 - p) / np.log1p(-w_n)
        if k > n_max:
            break
    if best is None:
        raise RuntimeError("no valid hypothesis found")
    E, R, t, inliers = best
    return E, R, t, inliers, best_support


def load_view_image(view_id, scene_dir):
    for subdir in ("", "images"):
        for ext in ("jpg", "jpeg", "png"):
            path = scene_dir / subdir / f"{view_id}.{ext}"
            if path.exists():
                return plt.imread(path)
    return None


def plot_needle_map(pts1, pts2, inliers, img, title):
    """Inliers red, outliers black, segment from x (view a) to y (view b) (slide 12)."""
    fig, ax = plt.subplots(figsize=(10, 7))
    if img is not None:
        ax.imshow(img)
    outliers = ~inliers
    ax.plot(pts1[0, outliers], pts1[1, outliers], 'k.', markersize=3)
    for k in np.flatnonzero(outliers):
        ax.plot([pts1[0, k], pts2[0, k]], [pts1[1, k], pts2[1, k]], 'k-', linewidth=0.5, alpha=0.5)
    ax.scatter(pts1[0, inliers], pts1[1, inliers], 20, 'r')
    for k in np.flatnonzero(inliers):
        ax.plot([pts1[0, k], pts2[0, k]], [pts1[1, k], pts2[1, k]], 'r-', linewidth=1)
    if img is None:
        ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_epipolar_lines(pts1, pts2, F, inlier_idx, img_shape, img_a, img_b, title):
    """Point and its epipolar line get the same color, in both views (slide 13):
    l1 = F^T y (image a), l2 = F x (image b)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6))
    w, h = img_shape
    if img_a is not None:
        ax1.imshow(img_a)
    if img_b is not None:
        ax2.imshow(img_b)
    colors = plt.cm.gist_rainbow(np.linspace(0, 1, len(inlier_idx), endpoint=False))
    for k, color in zip(inlier_idx, colors):
        x = e2p(pts1[:, k])
        y = e2p(pts2[:, k])
        l1 = F.T @ y  # epipolar line of y in image a (slide 13)
        l2 = F @ x    # epipolar line of x in image b (slide 13)
        ax1.plot(pts1[0, k], pts1[1, k], 'o', color=color, markersize=5)
        ax2.plot(pts2[0, k], pts2[1, k], 'o', color=color, markersize=5)
        for ax, l in ((ax1, l1), (ax2, l2)):
            xs = np.array([0, w])
            if abs(l[1]) > 1e-9:
                ys = -(l[0] * xs + l[2]) / l[1]
            else:
                xs = np.array([-l[2] / l[0]] * 2)
                ys = np.array([0, h])
            ax.plot(xs, ys, '-', color=color, linewidth=1)
    for ax, sub in ((ax1, "view a"), (ax2, "view b")):
        ax.set_xlim(0, w)
        ax.set_ylim(h, 0)
        ax.set_aspect("equal")
        ax.set_title(sub)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("view_a", nargs="?", default="01")
    parser.add_argument("view_b", nargs="?", default="02")
    parser.add_argument("--scene-dir", type=Path, default=None)
    parser.add_argument("--theta", type=float, default=2.0, help="Sampson-error inlier threshold [px]")
    parser.add_argument("--epi-subset", type=int, default=30, help="number of inliers shown as epipolar lines")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    scene_dir = args.scene_dir or (here / "data" / "scene_1")
    rng = np.random.default_rng(args.seed)

    K = load_K(scene_dir)
    pts1, pts2 = load_correspondences(args.view_a, args.view_b, scene_dir)
    n = pts1.shape[1]
    print(f"{n} tentative correspondences loaded (views {args.view_a}-{args.view_b})")

    E, R, t, inliers, support = ransac_essential(pts1, pts2, K, args.theta, rng)
    print(f"E:\n{E}\nR:\n{R}\nt (unit): {t}\n{int(support)}/{n} inliers")

    img_a = load_view_image(args.view_a, scene_dir)
    img_b = load_view_image(args.view_b, scene_dir)
    if img_a is not None:
        img_shape = (img_a.shape[1], img_a.shape[0])
    else:
        img_shape = (2 * K[0, 2], 2 * K[1, 2])  # assumed principal point ~ image centre
    F = np.linalg.inv(K).T @ E @ np.linalg.inv(K)  # F = K^-T E K^-1 (slide 11), for plotting epipolar lines

    fig1 = plot_needle_map(pts1, pts2, inliers, img_a,
                            title=f"Views {args.view_a}-{args.view_b}: inliers (red) / outliers (black)")
    fig1.savefig(scene_dir / f"fig_needlemap_{args.view_a}_{args.view_b}.png", dpi=150)

    inlier_idx = np.flatnonzero(inliers)
    step = max(1, len(inlier_idx) // args.epi_subset)
    subset = inlier_idx[::step][:args.epi_subset]
    fig2 = plot_epipolar_lines(pts1, pts2, F, subset, img_shape, img_a, img_b,
                                title=f"Views {args.view_a}-{args.view_b}: epipolar lines of {len(subset)} inliers")
    fig2.savefig(scene_dir / f"fig_epilines_{args.view_a}_{args.view_b}.png", dpi=150)

    print(f"Saved fig_needlemap_{args.view_a}_{args.view_b}.png and fig_epilines_{args.view_a}_{args.view_b}.png")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()

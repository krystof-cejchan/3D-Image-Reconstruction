"""
Term project phase 2: cameras and scene structure (slides 15-28).
Slide numbers in comments = numbers printed in the footer of term-project-slides.pdf.

we optimise the first pair's R and t on Sampson error,
triangulate an initial sparse point cloud
and then connect the rest of the cameras using P3P + reprojection refinement,
growing the point cloud with each camera joining.

You can visualise the results in rerun.



python phase2.py
python phase2.py --scene-dir data/scene_1 --n-images 12 --no-show
"""
import argparse
import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (registers 3D projection)
from scipy.linalg import null_space
from scipy.optimize import fmin

import corresp
import p3p
import ge
from toolbox_tp import (e2p, p2e, Pu2X, err_F_sampson,
                         sqc, PP2F, u_correct_sampson, X_chirality_apical_angle)
from phase1 import find_file, load_K, load_keypoints, load_view_image, ransac_essential

SAMPLE_SIZE_P3P = 3
P_SUCCESS = 0.99
MAX_ITER_P3P = 2000


def n_max_for(support, n, sample_size, p=P_SUCCESS):
    """Adaptive RANSAC stopping bound, N_max = log(1-P)/log(1-w^n)"""
    w_n = (support / n) ** sample_size
    if w_n <= 0.0:
        return np.inf
    if w_n >= 1.0:
        return 0.0
    return np.log(1.0 - p) / np.log1p(-w_n)


def rodrigues(phi):
    """ IMplementation of Rodrigues' rotation formula (slide 17)
    R(Phi) = I + sin(theta)/theta [Phi]_x + (1-cos(theta))/theta^2 [Phi]_x^2,
    theta = ||Phi||

    turns a 3-parameter rotation increment (axis * angle) into a 3x3 rotation matrix
    used for both the first-pair refinement (slide 17) and the new-camera
    reprojection refinement (slide 24), as a correction applied on top of an
    already "good" rotation.
    """
    angle = np.linalg.norm(phi)
    if angle < 1e-12:
        return np.eye(3)
    A = sqc(phi)
    return np.eye(3) + (np.sin(angle) / angle) * A + ((1 - np.cos(angle)) / angle ** 2) * (A @ A)


def optimize_first_pair(R_star, t_star, K, u1_px, u2_px):
    """Refining (R*, t*) by minimizing the summed Sampson error on inliers (slide 17).

    R_opt = R* R_r(Phi)
    t_opt = t* + t_i,   t_i = a*p + b*q with p, q spanning the plane orthogonal to t*
    """
    t_star = t_star / np.linalg.norm(t_star)
    basis = null_space(t_star.reshape(1, 3))  # 3x2, spans directions orthogonal to t* (hint on slide 17)
    p_dir, q_dir = basis[:, 0], basis[:, 1]
    P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    u1h, u2h = e2p(u1_px), e2p(u2_px)

    def err(params):
        R_opt = R_star @ rodrigues(params[:3])
        t_opt = t_star + params[3] * p_dir + params[4] * q_dir
        P2 = K @ np.hstack([R_opt, t_opt.reshape(3, 1)])
        return err_F_sampson(PP2F(P1, P2), u1h, u2h).sum()  # total Sampson error to minimise

    params = fmin(err, np.zeros(5), disp=False, xtol=1e-8, ftol=1e-8)
    R_opt = R_star @ rodrigues(params[:3])
    t_opt = t_star + params[3] * p_dir + params[4] * q_dir
    return R_opt, t_opt / np.linalg.norm(t_opt)  # normalisation of t_opt: unit base length (slide 17)


def triangulate_golden(P1, P2, u1_px, u2_px):
    """Sampson-corrected triangulation (slide 18)
    correct u1<->u2 onto F exactly then run the SVD triangulation with condition (slide 10)"""
    F = PP2F(P1, P2)
    nu1, nu2 = u_correct_sampson(F, e2p(u1_px), e2p(u2_px))
    return Pu2X(P1, P2, nu1, nu2)


def ransac_p3p(Xw, u_px, K, theta, rng, max_iter=MAX_ITER_P3P):
    """RANSAC over the P3P pose (slide 23)
    params:
    Xw: 4xN homogeneous world points,
    u_px: 2xN pixel projections
    Returns R, t, inliers.

    Each sample of 3 scene-to-image correspondences goes through p3p.p3p_grunert (slide 23),
    which returns up to 4 candidate positions of those same 3 points *in the camera's own frame*; for
    each candidate, p3p.XX2Rt_simple solves the absolute-orientation problem
    between the world-frame and camera-frame copies of the 3 points, giving the
    camera's (R, t). Every hypothesis is scored by reprojecting *all* tentative
    3D-2D correspondences (not just the 3 in the sample) and counting those
    within theta pixels (slide 23: "Use RANSAC scheme with reprojection error").
    """
    n = Xw.shape[1]
    Kinv = np.linalg.inv(K)
    P_for = lambda R, t: K @ np.hstack([R, t.reshape(3, 1)])

    best_support = -1.0
    best = None
    n_max = np.inf
    k = 0
    while k < max_iter:
        k += 1
        idx = rng.choice(n, SAMPLE_SIZE_P3P, replace=False)
        U = Kinv @ e2p(u_px[:, idx])  # normalized rays through the 3 sampled image points
        try:
            X_cam_sols = p3p.p3p_grunert(Xw[:, idx], U)
        except Exception:
            continue
        for Xc in X_cam_sols:
            R, t = p3p.XX2Rt_simple(Xw[:, idx], Xc)
            t = t.reshape(3)  # XX2Rt_simple returns a (3,1) column
            proj = p2e(P_for(R, t) @ Xw)  # reproject every tentative 3D point with this (R, t)
            err = np.linalg.norm(proj - u_px, axis=0)  # reprojection error in pixels
            inliers = err < theta
            support = float(inliers.sum())
            if support > best_support:
                best_support = support
                best = (R, t, inliers)
                n_max = n_max_for(support, n, SAMPLE_SIZE_P3P)
        if k > n_max:
            break
    if best is None:
        raise RuntimeError("P3P RANSAC found no valid hypothesis")
    return (*best, best_support)


def refine_new_camera(R_rans, t_rans, Xs, us, K):
    """Reprojection-error refinement of a newly estimated camera (slide 24)

    Same Rodrigues-increment trick as optimize_first_pair, but now t gets a free
    3-vector increment since the point cloud's scale is already fixed by the first pair - 6 free parameters: Phi (3)
    for the rotation increment, plus the translation increment itself (3).
    """
    # err_reproj and the fmin call below follow the hint code on slide 24
    def err_reproj(params, Xs, us, R_rans, t_rans, K):
        R = R_rans @ rodrigues(params[:3])
        t = t_rans + params[3:6]
        X_proj = p2e(K @ np.hstack([R, t[:, None]]) @ Xs)
        return np.sum(np.linalg.norm(X_proj - us, axis=0))  # total reprojection error (slide 24)

    params = fmin(err_reproj, np.zeros(6), args=(Xs, us, R_rans, t_rans, K),
                   disp=False, xtol=1e-8, ftol=1e-8)
    R_opt = R_rans @ rodrigues(params[:3])
    t_opt = t_rans + params[3:6]
    return R_opt, t_opt


def view_id(cam_idx):
    return f"{cam_idx + 1:02d}"


def sample_color(img, u_px):
    """Nearest-pixel RGB lookup for each column of u_px (2xN pixel coords). Returns 3xN uint8."""
    h, w = img.shape[:2]
    xs = np.clip(np.round(u_px[0]).astype(int), 0, w - 1)
    ys = np.clip(np.round(u_px[1]).astype(int), 0, h - 1)
    rgb = img[ys, xs, :3]
    if rgb.dtype != np.uint8:
        rgb = (np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)
    return rgb.T


def load_all_pairs(corr, n_images, scene_dir):
    """Feed every tentative image-to-image pairing found on disk into corr (slide 20)."""
    for i, j in itertools.combinations(range(n_images), 2):
        try:
            path = find_file(scene_dir, f"m_{view_id(i)}_{view_id(j)}.txt")
        except FileNotFoundError:
            continue
        m = np.loadtxt(path, dtype=int).reshape(-1, 2)
        if len(m) == 0:
            continue
        corr.add_pair(i, j, m)


def init_first_pair(corr, K, u_px, imgs, i1, i2, theta, rng, thr_angle):
    """Slides 17 and 19:
    refine (R, t) for the first pair, triangulate its inliers,
    and seed the Corresp object and the point cloud with the filtered result."""
    pts1, pts2 = u_px[i1][:, corr.get_m(i1, i2)[0]], u_px[i2][:, corr.get_m(i1, i2)[1]]
    _, R_star, t_star, inliers, support = ransac_essential(pts1, pts2, K, theta, rng)
    print(f"first pair {i1}-{i2}: {int(support)}/{pts1.shape[1]} essential-matrix inliers")

    R_opt, t_opt = optimize_first_pair(R_star, t_star, K, pts1[:, inliers], pts2[:, inliers])
    P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])  # P1 = K[I|0] slide 19
    P2 = K @ np.hstack([R_opt, t_opt.reshape(3, 1)])    # P2 = K[R_opt|t_opt] (slide 19)

    X = triangulate_golden(P1, P2, pts1[:, inliers], pts2[:, inliers])
    # keep only points in front of both cameras with enough apical angle (slide 19);
    # world frame == camera 1's frame here, so its own (R, t) is (I, 0)
    mask = X_chirality_apical_angle(X, np.eye(3), np.zeros(3), R_opt, t_opt, thr_angle)
    X_pcl = X[:, mask]
    colors = sample_color(imgs[i1], pts1[:, inliers][:, mask])

    idx = np.flatnonzero(inliers)[mask]
    corr.start(i1, i2, idx)  # seeds scene-to-image correspondences for both cameras (slide 21)
    print(f"  -> {X_pcl.shape[1]} initial 3D points after chirality/apical filtering")
    return P1, P2, R_opt, t_opt, X_pcl, colors


def glue_new_camera(corr, K, u_px, imgs, X_pcl, colors_pcl, P, R, t,
                     theta_p3p, theta_sampson, thr_angle, rng):
    """One step of stepwise camera gluing (slides 22-26): pick, estimate and
    refine a new camera's pose, then triangulate the new points it lets us see."""
    # pick the not-yet-selected (in visualisation, it is green camera) camera with the most tentative
    # scene-to-image correspondences (slide 23: "e.g., the one with the most...")
    green, counts = corr.get_green_cameras()
    i_new = green[np.argmax(counts)]

    X_idx, u_idx, _ = corr.get_Xu(i_new)  # tentative 3D-2D correspondences (slide 23)
    Xw = X_pcl[:, X_idx]
    u_px_new = u_px[i_new][:, u_idx]

    R_rans, t_rans, inl_rans, support = ransac_p3p(Xw, u_px_new, K, theta_p3p, rng)
    print(f"camera {i_new}: P3P {int(support)}/{Xw.shape[1]} inliers "
          f"({len(corr.get_selected_cameras())} already joined)")

    R_opt, t_opt = refine_new_camera(R_rans, t_rans, Xw[:, inl_rans], u_px_new[:, inl_rans], K)
    P[i_new] = K @ np.hstack([R_opt, t_opt.reshape(3, 1)])  # P_new = K[R_opt|t_opt] (slide 24)
    R[i_new], t[i_new] = R_opt, t_opt
    corr.join_camera(i_new, np.nonzero(inl_rans)[0])  # commits the verified inliers (slide 24)

    # slide 25: reconstruct new 3D points between the new camera and every
    # already-selected neighbour it has tentative image-to-image corr. with
    for ic in corr.get_cneighbours(i_new):
        m_new, m_ic = corr.get_m(i_new, ic)
        u1, u2 = e2p(u_px[i_new][:, m_new]), e2p(u_px[ic][:, m_ic])
        F = PP2F(P[i_new], P[ic])  # fundamental matrix from the two (now known) projection matrices (slide 25 step 1)
        inl_samps = err_F_sampson(F, u1, u2) < theta_sampson ** 2  # slide 25 step 2: Sampson inliers
        if not inl_samps.any():
            continue
        new_u1 = u_px[i_new][:, m_new[inl_samps]]
        # golden standard triangulation of the inliers (slide 25 step 3, method from slide 18)
        X_new = triangulate_golden(P[i_new], P[ic], new_u1, u_px[ic][:, m_ic[inl_samps]])
        # chirality + apical angle again (slide 25 step 4, same test as slide 19)
        mask = X_chirality_apical_angle(X_new, R[i_new], t[i_new], R[ic], t[ic], thr_angle)
        X_pcl = np.concatenate((X_pcl, X_new[:, mask]), axis=1)
        colors_pcl = np.concatenate((colors_pcl, sample_color(imgs[i_new], new_u1[:, mask])), axis=1)
        corr.new_x(i_new, ic, np.flatnonzero(inl_samps)[mask])  # update correspondences (slide 25)

    # skip real cross-camera verification (slide 26, footnote 2) - just drop the
    # remaining unverified tentative scene-to-image correspondences
    for ic in corr.get_selected_cameras():
        corr.verify_x(ic, np.array([], dtype=int))
    corr.finalize_camera()  # done appending this camera (slide 26)
    return X_pcl, colors_pcl


def plot_cameras(R, t, X_pcl, colors_pcl, selected, first_pair, title):
    """Camera locations, optical axes and a subset of the point cloud, with the initial
    pair in a different color (slide 27)."""
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(projection="3d")

    sub_idx = np.random.default_rng(0).choice(X_pcl.shape[1], min(3000, X_pcl.shape[1]), replace=False)
    sub, sub_colors = X_pcl[:, sub_idx], colors_pcl[:, sub_idx]
    ax.scatter(sub[0], sub[1], sub[2], s=2, c=(sub_colors.T / 255.0), alpha=0.8)

    for i in selected:
        C = -R[i].T @ t[i]  # camera center in world coords, C_i = -R_i^T t_i (slide 27)
        axis = R[i][2, :]  # optical axis = 3rd row of R (camera's +z in world coords) (slide 27)
        color = "tab:red" if i in first_pair else "tab:blue"
        ax.plot(*zip(C, C + 0.5 * axis), color=color, linewidth=2)
        ax.scatter(*C, color="black", s=15)
        ax.text(*C, str(i + 1), fontsize=8)

    # a handful of far-off, badly-triangulated points (near-parallel rays that still
    # scrape past the apical-angle threshold) would otherwise swallow the whole plot
    lo, hi = np.percentile(X_pcl[:3, :], [2, 98], axis=1)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])

    ax.set_title(title)
    ax.set_box_aspect((1, 1, 1))
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scene-dir", type=Path, default=None)
    parser.add_argument("--n-images", type=int, default=12)
    parser.add_argument("--first-pair", type=int, nargs=2, default=(0, 1))
    parser.add_argument("--theta", type=float, default=2.0, help="Sampson inlier threshold [px]")
    parser.add_argument("--theta-p3p", type=float, default=3.0, help="reprojection inlier threshold [px]")
    parser.add_argument("--thr-angle-deg", type=float, default=1.0, help="minimal apical angle [deg]")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--no-rerun", action="store_true", help="skip opening the Rerun viewer")
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    scene_dir = args.scene_dir or (here / "data" / "scene_1")
    rng = np.random.default_rng(args.seed)
    thr_angle = np.deg2rad(args.thr_angle_deg)

    K = load_K(scene_dir)
    u_px = [load_keypoints(view_id(i), scene_dir) for i in range(args.n_images)]
    imgs = [load_view_image(view_id(i), scene_dir) for i in range(args.n_images)]

    corr = corresp.Corresp(args.n_images)
    corr.verbose = 0
    load_all_pairs(corr, args.n_images, scene_dir)

    i1, i2 = args.first_pair
    P = [None] * args.n_images
    R = [None] * args.n_images
    t = [None] * args.n_images
    P1, P2, R_opt, t_opt, X_pcl, colors_pcl = init_first_pair(
        corr, K, u_px, imgs, i1, i2, args.theta, rng, thr_angle)
    P[i1], P[i2] = P1, P2
    R[i1], t[i1] = np.eye(3), np.zeros(3)
    R[i2], t[i2] = R_opt, t_opt

    while len(corr.get_selected_cameras()) < args.n_images:
        green, _ = corr.get_green_cameras()
        if len(green) == 0:
            print(f"stopping: no more cameras reachable via tentative correspondences "
                  f"({len(corr.get_selected_cameras())}/{args.n_images} joined)")
            break
        X_pcl, colors_pcl = glue_new_camera(corr, K, u_px, imgs, X_pcl, colors_pcl, P, R, t,
                                             args.theta_p3p, args.theta, thr_angle, rng)

    selected = corr.get_selected_cameras()
    print(f"\n{len(selected)}/{args.n_images} cameras joined, {X_pcl.shape[1]} 3D points")

    fig = plot_cameras(R, t, X_pcl, colors_pcl, selected, (i1, i2),
                        title=f"{len(selected)} cameras, {X_pcl.shape[1]} points "
                              f"(red = initial pair {i1 + 1}-{i2 + 1})")
    fig.savefig(scene_dir / "fig_cameras_pointcloud.png", dpi=150)
    print("Saved fig_cameras_pointcloud.png")

    # sparse point cloud export with the course ge library (slide 28)
    ply_path = scene_dir / "out_sparse.ply"
    g = ge.GePly(str(ply_path))
    g.points(X_pcl[:3, :] / X_pcl[3, :], color=colors_pcl)
    g.close()
    print(f"Saved {ply_path.name}")

    cams_path = scene_dir / "cameras.npz"
    cam_R, cam_t = np.stack([R[i] for i in selected]), np.stack([t[i] for i in selected])
    np.savez(cams_path, idx=np.array(selected), R=cam_R, t=cam_t, first_pair=np.array([i1, i2]))
    print(f"Saved {cams_path.name}")

    if not args.no_rerun:
        from view_ply import log_reconstruction
        log_reconstruction((X_pcl[:3, :] / X_pcl[3, :]).T, colors_pcl.T,
                            np.array(selected), cam_R, cam_t, (i1, i2))
        print("Logged reconstruction to Rerun")

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()

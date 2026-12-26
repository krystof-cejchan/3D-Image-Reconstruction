"""
Loads the calibrated camera poses estimated in Phase 2 (cameras.npz),
selects all horizontal and vertical pairs from the 3x4 camera grid,
rectifies each pair, computes disparity maps with OpenCV StereoSGBM,
triangulates dense 3D points in the original camera frames with chirality
and apical-angle filtering, fuses overlapping reconstructions, assigns
multi-view median RGB colors, and exports out_dense.ply + report figures.

Usage:
    python phase3.py
    python phase3.py --scene-dir data/scene_1 --scale 0.5 --voxel-size 0.004
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np

import ge
import rectify
from toolbox_tp import X_chirality_apical_angle

# All horizontal and vertical image pairs are used (slide 35).
# 3x4 camera grid for scene_1 (0-based indices):
#   row 0 (top):    00  01  02  03  (images 01..04)
#   row 1 (mid):    04  05  06  07  (images 05..08)
#   row 2 (bottom): 08  09  10  11  (images 09..12)
HORIZONTAL_PAIRS = [
    (0, 1), (1, 2), (2, 3),
    (4, 5), (5, 6), (6, 7),
    (8, 9), (9, 10), (10, 11),
]
VERTICAL_PAIRS = [
    (0, 4), (4, 8),
    (1, 5), (5, 9),
    (2, 6), (6, 10),
    (3, 7), (7, 11),
]


def load_ply_xyz(path):
    """Read XYZ vertices from a binary GePly file. Returns 3xN float64 array."""
    with open(path, "rb") as f:
        header = b""
        while True:
            line = f.readline()
            header += line
            if line.strip() == b"end_header":
                break
        lines = header.decode().splitlines()
        props = [l.split()[-1] for l in lines if l.startswith("property")]
        n = int(next(l for l in lines if l.startswith("element vertex")).split()[-1])
        has_color = "red" in props
        dtype = np.dtype([("xyz", "<f4", 3), ("rgb", "u1", 3)] if has_color else [("xyz", "<f4", 3)])
        data = np.fromfile(f, dtype=dtype, count=n)
    return data["xyz"].T.astype(np.float64)


def load_sparse_core(scene_dir):
    """Load the core (2nd-98th percentile) sparse 3D cloud from Phase 2 code if present."""
    ply_path = scene_dir / "out_sparse.ply"
    if not ply_path.exists():
        return None
    X = load_ply_xyz(ply_path)
    lo, hi = np.percentile(X, [2, 98], axis=1)
    in_core = np.all((X >= lo[:, None]) & (X <= hi[:, None]), axis=0)
    return X[:, in_core]


def triangulate_conditioned_batch(P1, P2, u1, u2, chunk_size=50_000):
    """Vectorized conditioned linear DLT triangulation (slide 10), similar to toolbox_tp.Pu2X.

    P1, P2: (3, 4) projection matrices.
    u1, u2: (3, N) homogeneous image coordinates.
    Returns (4, N) homogeneous 3D points normalized so w = 1.
    """
    n = u1.shape[1]
    X = np.empty((4, n), dtype=np.float64)
    p1_0, p1_1, p1_2 = P1[0], P1[1], P1[2]
    p2_0, p2_1, p2_2 = P2[0], P2[1], P2[2]

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        m = end - start
        x1 = u1[0, start:end] / u1[2, start:end]
        x2 = u1[1, start:end] / u1[2, start:end]
        y1 = u2[0, start:end] / u2[2, start:end]
        y2 = u2[1, start:end] / u2[2, start:end]

        D = np.empty((m, 4, 4), dtype=np.float64)
        D[:, 0, :] = x1[:, None] * p1_2[None, :] - p1_0[None, :]
        D[:, 1, :] = x2[:, None] * p1_2[None, :] - p1_1[None, :]
        D[:, 2, :] = y1[:, None] * p2_2[None, :] - p2_0[None, :]
        D[:, 3, :] = y2[:, None] * p2_2[None, :] - p2_1[None, :]

        # Column-wise numerical conditioning S = diag(1 / max(|D|, axis=0)) (slide 10)
        s = 1.0 / np.maximum(np.max(np.abs(D), axis=1), 1e-15)  # (m, 4)
        DS = D * s[:, None, :]
        # Right singular vector of DS for smallest singular value == smallest eigenvector of DS^T DS
        _, _, Vt = np.linalg.svd(DS, full_matrices=False)
        Xk_prime = Vt[:, -1, :]  # (m, 4)
        Xk = s * Xk_prime
        w = Xk[:, 3:4]
        w = np.where(np.abs(w) < 1e-15, 1e-15, w)
        X[:, start:end] = (Xk / w).T
    return X


def estimate_disparity_range(X_core, K, R1, t1, R2, t2, H1, H2, img_shape, margin_frac=0.12, min_margin=40.0):
    """Estimate tight (min_disp, max_disp) for a rectified pair using the sparse 3D scene core.

    Slide 32 asks for an appropriate disparity range for each pair; here it is derived
    automatically from the projected sparse points instead of being set by hand.
    """
    h0, w0 = img_shape[:2]
    if X_core is not None and X_core.shape[1] >= 20:
        X1 = R1 @ X_core + t1.reshape(3, 1)
        X2 = R2 @ X_core + t2.reshape(3, 1)
        u1 = K @ X1
        u2 = K @ X2
        vis = (X1[2] > 0) & (X2[2] > 0)
        u1e = u1[:2, vis] / u1[2:3, vis]
        u2e = u2[:2, vis] / u2[2:3, vis]
        in_img = (
            (u1e[0] >= 0) & (u1e[0] < w0) & (u1e[1] >= 0) & (u1e[1] < h0) &
            (u2e[0] >= 0) & (u2e[0] < w0) & (u2e[1] >= 0) & (u2e[1] < h0)
        )
        if np.sum(in_img) >= 20:
            ones = np.ones((1, int(np.sum(in_img))))
            r1 = H1 @ np.vstack([u1e[:, in_img], ones])
            r2 = H2 @ np.vstack([u2e[:, in_img], ones])
            d = (r1[0] / r1[2]) - (r2[0] / r2[2])
            d_lo, d_hi = np.percentile(d, [0.5, 99.5])
            margin = max(min_margin, margin_frac * (d_hi - d_lo))
            return int(np.floor(d_lo - margin)), int(np.ceil(d_hi + margin))
    return -500, 500


def compute_sgbm_disparity(img1Rect, img2Rect, H1, H2, orig_shape, min_disp, max_disp,
                           block_size=5, uniqueness_ratio=20, border_erode=16):
    """Compute StereoSGBM disparity map (slides 32-33) with eroded warped-boundary masking."""
    # Crop both images to the same size (slide 32)
    h = min(img1Rect.shape[0], img2Rect.shape[0])
    w = min(img1Rect.shape[1], img2Rect.shape[1])
    i1 = img1Rect[:h, :w]
    i2 = img2Rect[:h, :w]

    # OpenCV SGBM requires numDisparities > 0 and divisible by 16
    num_disp = max(16, int(np.ceil((max_disp - min_disp) / 16.0)) * 16)
    min_d = int(min_disp)
    cn = i1.shape[2] if i1.ndim == 3 else 1

    # SGBM setup from slide 32 (same speckle, disp12MaxDiff and P1/P2 formulas); by default we
    # use blockSize=5 and uniquenessRatio=20 instead of 3 and 30, plus the 3-way mode
    stereo = cv2.StereoSGBM_create(
        minDisparity=min_d,
        numDisparities=num_disp,
        blockSize=block_size,
        uniquenessRatio=uniqueness_ratio,
        speckleWindowSize=100,
        speckleRange=5,
        disp12MaxDiff=1,
        P1=8 * cn * block_size ** 2,
        P2=32 * cn * block_size ** 2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )

    # Zero-padding on left and right so negative/positive disparities do not clip borders (slide 32)
    pad_l = max(0, num_disp + min_d)
    pad_r = max(0, -min_d)
    pad_shape_l = (h, pad_l, cn) if i1.ndim == 3 else (h, pad_l)
    pad_shape_r = (h, pad_r, cn) if i1.ndim == 3 else (h, pad_r)
    pad1 = np.zeros(pad_shape_l, dtype=i1.dtype)
    pad2 = np.zeros(pad_shape_r, dtype=i1.dtype)
    i1_pad = np.hstack((pad1, i1, pad2))
    i2_pad = np.hstack((pad1, i2, pad2))

    disp_raw = stereo.compute(i1_pad, i2_pad)[:, pad_l : pad_l + w]
    disp = disp_raw.astype(np.float32) / 16.0  # 4-bit fixed-point scaling (slide 33)

    # Valid pixel masks eroded away from the warped black-border edges to eliminate border artifacts
    h0, w0 = orig_shape[:2]
    ones = np.full((h0, w0), 255, dtype=np.uint8)
    m1 = cv2.warpPerspective(ones, H1, (w, h), flags=cv2.INTER_NEAREST) > 0
    m2 = cv2.warpPerspective(ones, H2, (w, h), flags=cv2.INTER_NEAREST) > 0
    ksize = 2 * border_erode + 1
    ker = np.ones((ksize, ksize), dtype=np.uint8)
    m1 = cv2.erode(m1.astype(np.uint8), ker) > 0
    m2 = cv2.erode(m2.astype(np.uint8), ker) > 0

    u_grid = np.arange(w, dtype=np.float32)[None, :]
    u2_int = np.round(u_grid - disp).astype(np.int32)
    in_w = (u2_int >= 0) & (u2_int < w)
    u2_clip = np.clip(u2_int, 0, w - 1)
    v_grid = np.arange(h, dtype=np.int32)[:, None]

    valid = (disp_raw > min_d * 16) & m1 & in_w & m2[v_grid, u2_clip]
    return disp, valid


def reconstruct_pair(img1, img2, K, R1, t1, R2, t2, X_core, scale=0.5,
                     block_size=5, uniqueness_ratio=20, thr_angle_rad=np.deg2rad(1.5),
                     max_depth=14.0):
    """Full stereo reconstruction for a single pair (slides 31-34)."""
    # Relative pose (slide 31): R_{1->2} = R2 R1^T, t_{1->2} = -R2 R1^T t1 + t2
    R12 = R2 @ R1.T
    t12 = -R12 @ t1 + t2

    # Rectification homographies and rectified images (call signature from slide 31)
    H1, H2, r1, r2 = rectify.rectify(img1, img2, K, R12, t12, scale=scale)
    min_d, max_d = estimate_disparity_range(X_core, K, R1, t1, R2, t2, H1, H2, img1.shape)
    disp, valid = compute_sgbm_disparity(
        r1, r2, H1, H2, img1.shape, min_d, max_d,
        block_size=block_size, uniqueness_ratio=uniqueness_ratio,
    )

    vs, us = np.nonzero(valid)
    ds = disp[vs, us].astype(np.float64)
    n_valid = len(us)
    if n_valid == 0:
        return np.empty((3, 0)), (H1, H2, r1, r2, disp, valid, (min_d, max_d))

    # Map rectified correspondences [u, v, 1] ~ [u - d, v, 1] back to original images (slide 34)
    ones = np.ones(n_valid, dtype=np.float64)
    ur1 = np.vstack([us.astype(np.float64), vs.astype(np.float64), ones])
    ur2 = np.vstack([us.astype(np.float64) - ds, vs.astype(np.float64), ones])

    H1_inv = np.linalg.inv(H1)
    H2_inv = np.linalg.inv(H2)
    u1_orig = H1_inv @ ur1
    u2_orig = H2_inv @ ur2
    u1_orig /= u1_orig[2:3, :]
    u2_orig /= u2_orig[2:3, :]

    # Triangulate in original camera frames (slides 10 and 34)
    P1 = K @ np.hstack([R1, t1.reshape(3, 1)])
    P2 = K @ np.hstack([R2, t2.reshape(3, 1)])
    X_h = triangulate_conditioned_batch(P1, P2, u1_orig, u2_orig)

    # Chirality and apical-angle filtering (slides 19 and 34)
    mask = X_chirality_apical_angle(X_h, R1, t1, R2, t2, thr_angle_rad)

    # Reject distant sky/background mismatches (portal sits at Z ~ 2-5, trees ~ 6-12)
    Xe = X_h[:3, :]
    z1 = (R1[2:3, :] @ Xe + t1[2])[0]
    z2 = (R2[2:3, :] @ Xe + t2[2])[0]
    mask &= (z1 < max_depth) & (z2 < max_depth) & np.all(np.isfinite(Xe), axis=0)

    return Xe[:, mask], (H1, H2, r1, r2, disp, valid, (min_d, max_d))


def fuse_voxel_grid(X_list, voxel_size=0.004, min_count=2, bounds=None):
    """Fuse multi-pair 3D point clouds on a uniform voxel grid.

    Points falling in the same voxel are averaged, reducing stereo depth noise
    and keeping the exported cloud compact. Voxels with fewer than `min_count`
    contributing points are discarded to remove isolated single-pair speckles.
    """
    X_all = np.concatenate(X_list, axis=1)
    if bounds is not None:
        lo, hi = bounds
        in_b = np.all((X_all >= lo[:, None]) & (X_all <= hi[:, None]), axis=0)
        X_all = X_all[:, in_b]

    if X_all.shape[1] == 0:
        return np.empty((3, 0), dtype=np.float64)

    # Quantize to integer voxel indices
    origin = X_all.min(axis=1)
    ijk = np.floor((X_all - origin[:, None]) / voxel_size).astype(np.int64)
    dims = ijk.max(axis=1) + 1
    keys = ijk[0] + dims[0] * (ijk[1] + dims[1] * ijk[2])

    order = np.argsort(keys)
    keys_sorted = keys[order]
    X_sorted = X_all[:, order]

    uniq_idx = np.flatnonzero(np.concatenate(([True], keys_sorted[1:] != keys_sorted[:-1])))
    counts = np.diff(np.append(uniq_idx, len(keys_sorted)))

    # Sum coordinates per voxel using add.reduceat
    sums = np.add.reduceat(X_sorted, uniq_idx, axis=1)
    keep = counts >= min_count
    X_fused = sums[:, keep] / counts[keep][None, :]
    return X_fused


def collect_median_colors(X, imgs_rgb, K, R_all, t_all, chunk_size=100_000):
    """Collect element-wise median RGB color across all visible cameras (slide 34).

    X: (3, N) world coordinates.
    imgs_rgb: list of M (H, W, 3) uint8 RGB images.
    Returns (3, N) uint8 RGB colors.
    """
    n_pts = X.shape[1]
    n_cams = len(imgs_rgb)
    colors = np.zeros((3, n_pts), dtype=np.uint8)
    h, w = imgs_rgb[0].shape[:2]

    for start in range(0, n_pts, chunk_size):
        end = min(start + chunk_size, n_pts)
        m = end - start
        Xc = X[:, start:end]
        buf = np.full((n_cams, m, 3), np.nan, dtype=np.float32)

        for ci in range(n_cams):
            X_cam = R_all[ci] @ Xc + t_all[ci].reshape(3, 1)
            z = X_cam[2]
            front = z > 0.1
            if not np.any(front):
                continue
            u_h = K @ X_cam[:, front]
            u = np.round(u_h[0] / u_h[2]).astype(np.int32)
            v = np.round(u_h[1] / u_h[2]).astype(np.int32)
            in_img = (u >= 0) & (u < w) & (v >= 0) & (v < h)
            idx_front = np.flatnonzero(front)[in_img]
            buf[ci, idx_front, :] = imgs_rgb[ci][v[in_img], u[in_img], :]

        med = np.nanmedian(buf, axis=0)
        med = np.nan_to_num(med, nan=128.0)
        colors[:, start:end] = np.clip(np.round(med), 0, 255).astype(np.uint8).T
    return colors


def save_rectification_figure(r1, r2, out_path, n_lines=12, max_width=2000):
    """Save side-by-side rectified pair with horizontal epipolar lines (slide 31)."""
    # Crop trailing all-black columns individually for a clean side-by-side layout
    cols1 = np.flatnonzero(r1.sum(axis=(0, 2)) > 0)
    cols2 = np.flatnonzero(r2.sum(axis=(0, 2)) > 0)
    w1 = int(cols1[-1]) + 1 if len(cols1) else r1.shape[1]
    w2 = int(cols2[-1]) + 1 if len(cols2) else r2.shape[1]
    c1 = r1[:, :w1].copy()
    c2 = r2[:, :w2].copy()
    sep = np.full((c1.shape[0], 6, 3), 255, dtype=np.uint8)
    canvas = np.hstack([c1, sep, c2])

    h, w = canvas.shape[:2]
    ys = np.linspace(int(0.08 * h), int(0.92 * h), n_lines, dtype=int)
    for y in ys:
        cv2.line(canvas, (0, int(y)), (w - 1, int(y)), (0, 0, 230), 2)

    if w > max_width:
        scale = max_width / float(w)
        canvas = cv2.resize(canvas, (max_width, int(round(h * scale))), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out_path), canvas)


def save_disparity_figure(disp, valid, out_path, max_width=1400):
    """Save jet-colormapped disparity map with invalid pixels black + colorbar (slide 33)."""
    h, w = disp.shape
    # Crop empty right padding columns
    cols = np.flatnonzero(valid.any(axis=0))
    w_crop = min(w, int(cols[-1]) + 20) if len(cols) else w
    disp_c = disp[:, :w_crop]
    valid_c = valid[:, :w_crop]

    lo, hi = np.percentile(disp_c[valid_c], [2, 98])
    norm = np.clip((disp_c - lo) / max(1e-6, hi - lo), 0.0, 1.0)
    cm = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    vis = np.zeros_like(cm)
    vis[valid_c] = cm[valid_c]

    if w_crop > max_width:
        s = max_width / float(w_crop)
        vis = cv2.resize(vis, (max_width, int(round(h * s))), interpolation=cv2.INTER_NEAREST)

    # Append a neat vertical colorbar on a white margin
    vh, vw = vis.shape[:2]
    bar_w = 36
    pad_l, pad_r = 24, 90
    panel = np.full((vh, pad_l + bar_w + pad_r, 3), 255, dtype=np.uint8)
    grad = np.linspace(255, 0, vh - 40, dtype=np.uint8)[:, None]
    bar = cv2.applyColorMap(np.repeat(grad, bar_w, axis=1), cv2.COLORMAP_JET)
    panel[20 : vh - 20, pad_l : pad_l + bar_w] = bar
    cv2.rectangle(panel, (pad_l, 20), (pad_l + bar_w, vh - 20), (40, 40, 40), 1)
    for frac, val in ((0.0, hi), (0.5, 0.5 * (lo + hi)), (1.0, lo)):
        y_txt = int(24 + frac * (vh - 48))
        cv2.putText(panel, f"{val:.0f} px", (pad_l + bar_w + 8, y_txt + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA)

    out = np.hstack([vis, panel])
    cv2.imwrite(str(out_path), out)


def render_point_cloud_view(X, colors_rgb, cam_pos, look_at, up=(0.0, -1.0, 0.0),
                            width=1600, height=1100, fov_deg=45.0, point_radius=1,
                            cameras=None):
    """Z-buffered perspective software renderer for MeshLab-style white-background figures."""
    cam_pos = np.asarray(cam_pos, dtype=np.float64)
    look_at = np.asarray(look_at, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)

    z_axis = look_at - cam_pos
    z_axis /= np.linalg.norm(z_axis)
    x_axis = np.cross(z_axis, up)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)  # +y downwards in image coordinates

    R_v = np.vstack([x_axis, y_axis, z_axis])
    t_v = -R_v @ cam_pos
    f = 0.5 * width / np.tan(np.deg2rad(0.5 * fov_deg))
    cx, cy = 0.5 * width, 0.5 * height

    Xc = R_v @ X + t_v[:, None]
    z = Xc[2]
    front = z > 0.2
    Xc = Xc[:, front]
    z = z[front]
    cols = colors_rgb[:, front]

    u = np.round(f * (Xc[0] / z) + cx).astype(np.int32)
    v = np.round(f * (Xc[1] / z) + cy).astype(np.int32)
    in_img = (u >= point_radius) & (u < width - point_radius) & (v >= point_radius) & (v < height - point_radius)
    u, v, z, cols = u[in_img], v[in_img], z[in_img], cols[:, in_img]

    # Back-to-front painter's sort so closest point overwrites farther points
    order = np.argsort(z)[::-1]
    u, v, cols = u[order], v[order], cols[:, order]

    img = np.full((height, width, 3), 255, dtype=np.uint8)
    bgr = cols[[2, 1, 0], :].T  # RGB -> BGR for OpenCV
    if point_radius == 0:
        img[v, u] = bgr
    else:
        for dy in range(-point_radius, point_radius + 1):
            for dx in range(-point_radius, point_radius + 1):
                if dx * dx + dy * dy <= point_radius * point_radius + 1:
                    img[v + dy, u + dx] = bgr

    if cameras is not None:
        cam_idx, cam_R, cam_t, first_pair = cameras
        for ci, Ri, ti in zip(cam_idx, cam_R, cam_t):
            C = -Ri.T @ ti
            tip = C + 0.45 * Ri[2]
            pts3 = np.column_stack([C, tip])
            pc = R_v @ pts3 + t_v[:, None]
            if np.all(pc[2] > 0.1):
                px = (f * (pc[0] / pc[2]) + cx).astype(int)
                py = (f * (pc[1] / pc[2]) + cy).astype(int)
                col = (30, 30, 220) if int(ci) in first_pair else (200, 90, 20)
                cv2.line(img, (px[0], py[0]), (px[1], py[1]), col, 3, cv2.LINE_AA)
                cv2.circle(img, (px[0], py[0]), 6, (20, 20, 20), -1, cv2.LINE_AA)
                cv2.putText(img, f"{int(ci)+1:02d}", (px[0] + 8, py[0] - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 2, cv2.LINE_AA)
    return img


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--scene-dir", type=Path, default=None)
    parser.add_argument("--scale", type=float, default=0.5,
                        help="rectification scale relative to original image center")
    parser.add_argument("--block-size", type=int, default=5, help="StereoSGBM blockSize")
    parser.add_argument("--uniqueness", type=int, default=20, help="StereoSGBM uniquenessRatio")
    parser.add_argument("--thr-angle-deg", type=float, default=1.5, help="minimum apical angle [deg]")
    parser.add_argument("--max-depth", type=float, default=12.0, help="maximum camera-frame depth [world units]")
    parser.add_argument("--voxel-size", type=float, default=0.004, help="3D voxel fusion size [world units]")
    parser.add_argument("--min-voxel-count", type=int, default=2,
                        help="minimum point count per voxel to suppress single-pair speckles")
    parser.add_argument("--no-rerun", action="store_true", help="skip opening Rerun viewer")
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    scene_dir = args.scene_dir or (here / "data" / "scene_1")
    t_start = time.time()

    K = np.loadtxt(scene_dir / "K.txt")
    cams = np.load(scene_dir / "cameras.npz")
    cam_idx = cams["idx"]
    R_arr, t_arr = cams["R"], cams["t"]
    first_pair = tuple(int(x) for x in cams["first_pair"])

    # Map camera index -> (R, t)
    R = {int(i): R_arr[k] for k, i in enumerate(cam_idx)}
    t = {int(i): t_arr[k] for k, i in enumerate(cam_idx)}
    n_cams = len(cam_idx)

    imgs_bgr = [cv2.imread(str(scene_dir / "images" / f"{i + 1:02d}.jpg")) for i in range(n_cams)]
    imgs_rgb = [cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in imgs_bgr]
    X_core = load_sparse_core(scene_dir)
    thr_angle = np.deg2rad(args.thr_angle_deg)

    all_pairs = [("H", p) for p in HORIZONTAL_PAIRS] + [("V", p) for p in VERTICAL_PAIRS]
    X_per_pair = []
    stats = []

    print(f"Reconstructing {len(all_pairs)} stereo pairs (9 horizontal + 8 vertical) at scale={args.scale}...")
    print(f"{'Pair':<9} | {'Rectified':>11} | {'Disp range':>13} | {'Valid px':>9} | {'3D pts':>9} | {'Time':>6}")
    print("-" * 72)

    for kind, (i, j) in all_pairs:
        t0 = time.time()
        X_ij, dbg = reconstruct_pair(
            imgs_bgr[i], imgs_bgr[j], K, R[i], t[i], R[j], t[j], X_core,
            scale=args.scale, block_size=args.block_size,
            uniqueness_ratio=args.uniqueness, thr_angle_rad=thr_angle,
            max_depth=args.max_depth,
        )
        H1, H2, r1, r2, disp, valid, (min_d, max_d) = dbg
        dt = time.time() - t0
        X_per_pair.append(X_ij)
        stats.append((kind, i, j, r1.shape[1], r1.shape[0], min_d, max_d, int(valid.sum()), X_ij.shape[1], dt))
        print(f"{kind} {i+1:02d}-{j+1:02d}  | {r1.shape[1]:4d}x{r1.shape[0]:<4d}  | "
              f"[{min_d:4d}, {max_d:4d}] | {int(valid.sum()):9d} | {X_ij.shape[1]:9d} | {dt:5.2f}s")

        # Save representative rectification & disparity verification figures (slides 31 & 33)
        if (i, j) in ((0, 1), (4, 8)):
            tag = f"{i+1:02d}_{j+1:02d}"
            save_rectification_figure(r1, r2, scene_dir / f"fig_rectified_{tag}.png")
            save_disparity_figure(disp, valid, scene_dir / f"fig_disparity_{tag}.png")

    raw_total = sum(x.shape[1] for x in X_per_pair)
    print("-" * 72)
    print(f"Raw triangulated 3D points across {len(all_pairs)} pairs: {raw_total:,}")

    # Restrict fusion to a generous bounding box around the sparse scene core to discard far trees/sky
    bounds = None
    if X_core is not None:
        lo = np.percentile(X_core, 1, axis=1) - np.array([1.0, 0.8, 1.0])
        hi = np.percentile(X_core, 99, axis=1) + np.array([1.2, 0.8, 2.0])
        bounds = (lo, hi)

    t_fuse = time.time()
    X_dense = fuse_voxel_grid(X_per_pair, voxel_size=args.voxel_size,
                              min_count=args.min_voxel_count, bounds=bounds)
    print(f"Fused dense point cloud (voxel={args.voxel_size}, min_count={args.min_voxel_count}): "
          f"{X_dense.shape[1]:,} points ({time.time() - t_fuse:.2f}s)")

    # Collect element-wise median RGB color across all 12 views (slide 34)
    t_col = time.time()
    colors_dense = collect_median_colors(X_dense, imgs_rgb, K, [R[i] for i in range(n_cams)], [t[i] for i in range(n_cams)])
    print(f"Collected multi-view median RGB colors ({time.time() - t_col:.2f}s)")

    # Export binary PLY using course ge library (slide 35)
    ply_path = scene_dir / "out_dense.ply"
    g = ge.GePly(str(ply_path))
    g.points(X_dense, color=colors_dense)
    g.close()
    print(f"Saved {ply_path.name} ({ply_path.stat().st_size / (1024 * 1024):.1f} MB)")

    # Save rendered 3D views of the dense point cloud for the report
    center = np.median(X_dense, axis=1)
    # 1. Front 3/4 view of the portal + foreground pavement (similar to the view on slide 35)
    img_front = render_point_cloud_view(
        X_dense, colors_dense,
        cam_pos=center + np.array([2.4, -0.55, -3.7]),
        look_at=center + np.array([-0.15, -0.10, 0.0]),
        width=1600, height=1100, fov_deg=46.0, point_radius=1,
    )
    cv2.imwrite(str(scene_dir / "fig_dense_front.png"), img_front)

    # 2. Oblique side-left view showing 3D depth relief of pilasters, pediment, and doorway
    img_oblique = render_point_cloud_view(
        X_dense, colors_dense,
        cam_pos=center + np.array([-1.6, -0.65, -3.5]),
        look_at=center + np.array([-0.05, -0.05, 0.05]),
        width=1600, height=1100, fov_deg=46.0, point_radius=1,
    )
    cv2.imwrite(str(scene_dir / "fig_dense_oblique.png"), img_oblique)

    # 3. Wide elevated overview showing the dense portal together with all 12 cameras
    cam_centers = np.array([-Ri.T @ ti for Ri, ti in zip(R_arr, t_arr)])
    scene_mid = 0.5 * (center + cam_centers.mean(axis=0))
    img_overview = render_point_cloud_view(
        X_dense, colors_dense,
        cam_pos=scene_mid + np.array([3.6, -4.6, -5.6]),
        look_at=scene_mid + np.array([-0.1, 0.0, 0.3]),
        width=1600, height=1100, fov_deg=50.0, point_radius=1,
        cameras=(cam_idx, R_arr, t_arr, first_pair),
    )
    cv2.imwrite(str(scene_dir / "fig_dense_cameras.png"), img_overview)

    print(f"Saved report figures in {scene_dir} (total elapsed: {time.time() - t_start:.1f}s)")

    if not args.no_rerun:
        try:
            from view_ply import log_reconstruction
            log_reconstruction(X_dense.T, colors_dense.T, cam_idx, R_arr, t_arr, first_pair,
                               recording_name="phase3-dense-reconstruction")
            print("Logged dense reconstruction to Rerun")
        except ImportError:
            pass


if __name__ == "__main__":
    main()

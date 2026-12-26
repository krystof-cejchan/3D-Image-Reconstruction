"""Calibrated two-view stereo rectification (Fusiello-style planar rectification).

Matches the course API from term-project-slides.pdf (slide 31):
    H1, H2, img1Rect, img2Rect = rectify.rectify(img1, img2, K, R12, t12)

Given two views sharing calibration matrix K with relative pose (R12, t12)
mapping camera 1 coordinates to camera 2 coordinates (X_2 = R12 @ X_1 + t12),
computes rectifying homographies H1, H2 such that corresponding epipolar lines
become identical horizontal scanlines (v_1 == v_2) and warps both images.
"""
import cv2
import numpy as np


def _project_grid_bounds(H, w, h, min_depth_ratio=0.35, n_grid=25):
    """Return (x_min, x_max, y_min, y_max) of the well-conditioned warped image region.

    Points whose projective depth falls below min_depth_ratio of the image
    center's projective depth (near-epipole corners under forward motion) are
    excluded so extreme projective stretching cannot blow up the canvas size.
    """
    xs = np.linspace(0.0, w - 1.0, n_grid)
    ys = np.linspace(0.0, h - 1.0, n_grid)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.vstack([gx.ravel(), gy.ravel(), np.ones(gx.size)])

    ctr = H @ np.array([0.5 * (w - 1.0), 0.5 * (h - 1.0), 1.0])
    w_ctr = ctr[2]
    if w_ctr <= 0:
        raise ValueError("Image center lies behind the rectified focal plane")

    warped = H @ pts
    valid = warped[2] >= min_depth_ratio * w_ctr
    if not np.any(valid):
        raise ValueError("No valid points remain inside rectified image bounds")

    u = warped[0, valid] / warped[2, valid]
    v = warped[1, valid] / warped[2, valid]
    return float(u.min()), float(u.max()), float(v.min()), float(v.max())


def compute_rectification_homographies(K, R12, t12, img_shape, scale=1.0,
                                       min_depth_ratio=0.35, max_dim=4000):
    """Compute rectifying homographies (H1, H2) and output canvas size (out_w, out_h).

    Parameters
    ----------
    K : (3, 3) ndarray
        Shared camera calibration matrix.
    R12 : (3, 3) ndarray
        Relative rotation from camera 1 to camera 2: R12 = R2 @ R1.T.
    t12 : (3,) or (3, 1) ndarray
        Relative translation from camera 1 to camera 2: t12 = -R12 @ t1 + t2.
    img_shape : tuple
        (height, width) of the input images.
    scale : float, optional
        Target resolution scale relative to the original image center (default 1.0).
    min_depth_ratio : float, optional
        Minimum projective depth ratio relative to image center when computing
        bounding boxes (prevents near-epipole corner blow-up).
    max_dim : int, optional
        Safety cap on the maximum output canvas dimension (in pixels).

    Returns
    -------
    H1, H2 : (3, 3) ndarray
        Homographies mapping original pixel coordinates to rectified pixel coordinates.
    out_size : (width, height) tuple of int
        Common output canvas size for cv2.warpPerspective.
    """
    h, w = img_shape[:2]
    t12 = np.asarray(t12, dtype=float).reshape(3)
    R12 = np.asarray(R12, dtype=float).reshape(3, 3)
    K = np.asarray(K, dtype=float).reshape(3, 3)

    # Camera 2 center in camera 1's frame: C2 = -R12^T t12
    # Align rectified +x axis (e1) with C2 - C1 = C2 so disparity d = u1 - u2 > 0
    # corresponds to points in front of the stereo rig.
    C2 = -R12.T @ t12
    b_norm = np.linalg.norm(C2)
    if b_norm < 1e-12:
        raise ValueError("Zero baseline between cameras; cannot rectify")
    e1 = C2 / b_norm

    # Average optical axis in camera 1 frame
    z1 = np.array([0.0, 0.0, 1.0])
    z2 = R12.T @ z1
    z_avg = z1 + z2

    # Right-handed rectified basis [e1; e2; e3] with e2 orthogonal to baseline and z_avg
    e2 = np.cross(z_avg, e1)
    e2_norm = np.linalg.norm(e2)
    if e2_norm < 1e-12:
        # Degenerate pure-forward motion along optical axis
        e2 = np.cross(np.array([0.0, 1.0, 0.0]), e1)
        e2_norm = np.linalg.norm(e2)
    e2 = e2 / e2_norm
    e3 = np.cross(e1, e2)
    if np.dot(e3, z_avg) < 0:
        e2 = -e2
        e3 = -e3

    R_rect = np.vstack([e1, e2, e3])

    # Choose focal length so local magnification at the image centers matches `scale`
    z_c1 = float(np.dot(e3, z1))
    z_c2 = float(np.dot(e3, z2))
    s_center = 0.5 * (z_c1 + z_c2)
    f_orig = 0.5 * (K[0, 0] + K[1, 1])
    f_new = scale * s_center * f_orig

    K_new = np.array([[f_new, 0.0, 0.0],
                      [0.0, f_new, 0.0],
                      [0.0, 0.0, 1.0]], dtype=float)
    K_inv = np.linalg.inv(K)

    H1_raw = K_new @ R_rect @ K_inv
    H2_raw = K_new @ R_rect @ R12.T @ K_inv

    x1_min, x1_max, y1_min, y1_max = _project_grid_bounds(H1_raw, w, h, min_depth_ratio)
    x2_min, x2_max, y2_min, y2_max = _project_grid_bounds(H2_raw, w, h, min_depth_ratio)

    # Vertical intersection guarantees both rectified images share identical scanlines
    # and avoids empty all-black top/bottom margins.
    y_min = max(y1_min, y2_min)
    y_max = min(y1_max, y2_max)
    if y_max <= y_min:
        y_min = min(y1_min, y2_min)
        y_max = max(y1_max, y2_max)

    out_h = int(np.ceil(y_max - y_min))
    w1 = int(np.ceil(x1_max - x1_min))
    w2 = int(np.ceil(x2_max - x2_min))
    out_w = max(w1, w2)

    # Safety uniform rescale if any extreme geometry still exceeds max_dim
    extra_scale = 1.0
    if max(out_w, out_h) > max_dim:
        extra_scale = max_dim / float(max(out_w, out_h))
        x1_min *= extra_scale
        x2_min *= extra_scale
        y_min *= extra_scale
        out_w = int(np.ceil(out_w * extra_scale))
        out_h = int(np.ceil(out_h * extra_scale))

    S_extra = np.diag([extra_scale, extra_scale, 1.0])
    T1 = np.array([[1.0, 0.0, -x1_min],
                   [0.0, 1.0, -y_min],
                   [0.0, 0.0, 1.0]], dtype=float)
    T2 = np.array([[1.0, 0.0, -x2_min],
                   [0.0, 1.0, -y_min],
                   [0.0, 0.0, 1.0]], dtype=float)

    H1 = T1 @ S_extra @ H1_raw
    H2 = T2 @ S_extra @ H2_raw
    return H1, H2, (out_w, out_h)


def rectify(img1, img2, K, R12, t12, scale=1.0, min_depth_ratio=0.35, max_dim=4000):
    """Rectify stereo image pair (img1, img2) given K and relative pose (R12, t12).

    Returns
    -------
    H1, H2 : (3, 3) ndarray
        Rectification homographies mapping original image coordinates to rectified ones.
    img1Rect, img2Rect : ndarray
        Rectified images warped onto a common (out_h, out_w) canvas with aligned rows.
    """
    H1, H2, (out_w, out_h) = compute_rectification_homographies(
        K, R12, t12, img1.shape, scale=scale,
        min_depth_ratio=min_depth_ratio, max_dim=max_dim,
    )
    img1Rect = cv2.warpPerspective(img1, H1, (out_w, out_h), flags=cv2.INTER_LINEAR)
    img2Rect = cv2.warpPerspective(img2, H2, (out_w, out_h), flags=cv2.INTER_LINEAR)
    return H1, H2, img1Rect, img2Rect

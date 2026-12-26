"""Toolbox functions for the term project (term-project-slides.pdf, slides 9-11, 14, 18-19).
Slide numbers in comments = numbers printed in the footer of term-project-slides.pdf.

points are [x, y, w], lines are [a, b, c] with
a*x + b*y + c = 0.
"""
import numpy as np


def e2p(u):
    u = np.asarray(u, dtype=float)
    if u.ndim == 1:
        return np.append(u, 1.0)
    return np.vstack([u, np.ones((1, u.shape[1]))])


def p2e(u_p):
    u_p = np.asarray(u_p, dtype=float)
    if u_p.ndim == 1:
        return u_p[:2] / u_p[2]
    return u_p[:2, :] / u_p[2, :]


def Pu2X(P1, P2, u1, u2):
    """Linear triangulation with numerical conditioning (slide 10).

    P1, P2: 3x4 camera matrices. u1, u2: 3xN homogeneous points, column k of u1
    matches column k of u2. Returns 4xN homogeneous 3D points.
    """
    n = u1.shape[1]
    X = np.empty((4, n))
    for k in range(n):
        x1, x2 = u1[0, k] / u1[2, k], u1[1, k] / u1[2, k]
        y1, y2 = u2[0, k] / u2[2, k], u2[1, k] / u2[2, k]
        # DLT: each view contributes 2 rows x_i (P_i^3 X) - P_i^{1 or 2} X = 0
        # (cross product of the image point with P@X, slide 10)
        D = np.vstack([
            x1 * P1[2, :] - P1[0, :],
            x2 * P1[2, :] - P1[1, :],
            y1 * P2[2, :] - P2[0, :],
            y2 * P2[2, :] - P2[1, :],
        ])
        # numerical conditioning (slide 10): rescale each column of D by its max
        # abs value first, so X is solved for in units where D is well-scaled,
        # then undo the scaling on the result - otherwise the smallest singular
        # vector of D^T D is dominated by whichever column happens to be largest
        S = np.diag(1.0 / np.max(np.abs(D), axis=0))
        DS = D @ S
        u, _, _ = np.linalg.svd(DS.T @ DS)  # SVD and back-substitution as in the slide 10 hint
        Xk = u[:, -1]  # smallest singular vector = least-squares null space of DS
        X[:, k] = (S @ Xk) / (S[-1, :] @ Xk)  # undo conditioning, normalize w=1
    return X


def EutoRt(E, u1, u2):
    """Decompose E into (R, t), picking the chirality-consistent option (slides 9-10).

    u1, u2: 3xN normalized correspondences (K^-1 already applied), used for the
    chirality check. Returns (R, t), or ([], None) if no option passes.
    """
    # E = U diag(1,1,0) V^T (slide 9); forcing det(U)=det(V)=1 keeps R a proper
    # rotation (not a reflection) in the formulas below
    U, _, Vt = np.linalg.svd(E)
    U = np.linalg.det(U) * U
    V = np.linalg.det(Vt.T) * Vt.T

    P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
    # 4 candidate decompositions (slide 9): R = U W^(+-1) V^T, t = +-U's 3rd column
    # (W rotates 90 deg about z - see the W matrix built below); only one of the
    # 4 puts every point in front of both cameras (chirality, slide 10)
    for alpha in (1.0, -1.0):
        W = np.array([[0.0, alpha, 0.0], [-alpha, 0.0, 0.0], [0.0, 0.0, 1.0]])
        R = U @ W @ V.T
        for beta in (1.0, -1.0):
            t = -beta * U[:, 2]
            P2 = np.hstack([R, t.reshape(3, 1)])
            X = Pu2X(P1, P2, u1, u2)
            depth1 = (P1 @ X)[2, :]  # z-coordinate in camera 1 frame = depth
            depth2 = (P2 @ X)[2, :]  # z-coordinate in camera 2 frame = depth
            if np.all(depth1 > 0) and np.all(depth2 > 0):
                return R, t
    return [], None


def err_F_sampson(F, u1, u2):
    """Squared Sampson error for u1 ~ u2 (slide 11).

    eps(x,y)^2 = (y^T F x)^2 / (||S F x||^2 + ||S F^T y||^2), S = [[1,0,0],[0,1,0]]
    (i.e. the denominator only sums the first two, non-homogeneous components of
    F x and F^T y) - a first-order approximation to the geometric reprojection
    error, cheap to evaluate for the whole correspondence set during RANSAC.
    """
    Fx = F @ u1
    Fty = F.T @ u2
    numer = (np.sum(u2 * Fx, axis=0)) ** 2  # (y^T F x)^2
    denom = Fx[0, :] ** 2 + Fx[1, :] ** 2 + Fty[0, :] ** 2 + Fty[1, :] ** 2
    return numer / denom


def sqc(x):
    """3x3 skew-symmetric matrix of a 3-vector x, so sqc(x) @ y == cross(x, y).
    Used below to build F as [e]_x M (slide 18) and, in phase2.py, inside
    Rodrigues' formula and to turn a translation into [t]_x for E = [t]_x R.
    """
    x = np.asarray(x).reshape(3)
    return np.array([[0, -x[2], x[1]],
                      [x[2], 0, -x[0]],
                      [-x[1], x[0], 0]])


def PP2F(P1, P2):
    """Fundamental matrix from two camera matrices (slide 18).

    P_i = [Q_i | q_i]. F = (Q1 Q2^-1)^T [q1 - (Q1 Q2^-1) q2]_x - this is the
    general two-camera formula (no assumption that P1 is canonical), needed
    because phase2.py calls this between arbitrary already-reconstructed cameras,
    not just the canonical first pair.
    """
    Q1, q1 = P1[:, :3], P1[:, 3]
    Q2, q2 = P2[:, :3], P2[:, 3]
    M = Q1 @ np.linalg.inv(Q2)
    return M.T @ sqc(q1 - M @ q2)


def u_correct_sampson(F, u1, u2):
    """One Sampson-correction step, moving u1, u2 onto the epipolar geometry of F
    exactly (to first order) - the "golden standard" correction (slide 18):

        [xc]   [x]      y^T F x       [(F1)^T y]
        [yc] = [y] - ------------- *  [(F2)^T y]
                      ||SFx||^2 +     [(F^1)^T x]
                      ||SF^T y||^2    [(F^2)^T x]

    where F_i is the i-th column of F and (F^i)^T the i-th row - equivalently
    (F^T y)[0:2] and (F x)[0:2], computed below as Fty/Fx. Correcting before
    triangulating (rather than triangulating the raw, noisy points) is what
    makes this the "golden standard" method instead of plain DLT.
    """
    Fx = F @ u1
    Fty = F.T @ u2
    eps = np.sum(u2 * Fx, axis=0)  # y^T F x
    denom = Fx[0, :] ** 2 + Fx[1, :] ** 2 + Fty[0, :] ** 2 + Fty[1, :] ** 2
    corr = (eps / denom) * np.vstack([Fty[0, :], Fty[1, :], Fx[0, :], Fx[1, :]])
    xy = np.vstack([u1[:2, :], u2[:2, :]]) - corr
    return e2p(xy[:2, :]), e2p(xy[2:, :])


def X_chirality_apical_angle(X, R_w1, t_w1, R_w2, t_w2, thr_a):
    """Keep points in front of both cameras with apical angle >= thr_a [rad] (slide 19).

    X: 4xN homogeneous points in the world frame. R_wi, t_wi: camera i's pose,
    world-to-camera (x_cam = R_wi @ X + t_wi), as used in P_i = K [R_wi t_wi].

    Apical angle: alpha = acos( (C1-X)^T(C2-X) / (||C1-X|| ||C2-X||) ) >= thr_a,
    C_i = -R_wi^T t_wi being camera i's center in world coordinates (slide 19) -
    points seen under a near-zero angle from both cameras (near-parallel rays,
    e.g. far away or close to the baseline) triangulate to wildly unstable depth,
    so they're dropped alongside the usual chirality (in-front-of-both-cameras)
    check from slide 10.
    """
    Xe = X[:3, :] / X[3, :]
    depth1 = (R_w1 @ Xe + t_w1.reshape(3, 1))[2, :]
    depth2 = (R_w2 @ Xe + t_w2.reshape(3, 1))[2, :]
    chirality = (depth1 > 0) & (depth2 > 0)

    C1 = (-R_w1.T @ t_w1).reshape(3, 1)
    C2 = (-R_w2.T @ t_w2).reshape(3, 1)
    v1, v2 = C1 - Xe, C2 - Xe
    cos_a = np.sum(v1 * v2, axis=0) / (np.linalg.norm(v1, axis=0) * np.linalg.norm(v2, axis=0))
    angle = np.arccos(np.clip(cos_a, -1.0, 1.0))

    return chirality & (angle >= thr_a)




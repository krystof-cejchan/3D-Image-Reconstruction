"""Open a phase2.py reconstruction (point cloud + camera poses) in the Rerun viewer.

Run standalone to reopen a previous run's out_sparse.ply/cameras.npz:
    python view_ply.py [path/to/scene_dir]

log_reconstruction() is also imported directly by phase2.py, so a fresh run shows
itself in Rerun right after the calculations finish, without a disk round-trip.
"""
import sys
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as rrb


def log_reconstruction(pts, colors, idx, R, t, first_pair, recording_name="phase2-reconstruction"):
    """pts: Nx3 world points. colors: Nx3 uint8 or None. idx: camera ids (0-based)
    for the N cameras in R, t (each 3x3 / 3-vector, world-to-camera). first_pair:
    the two 0-based camera ids to highlight in red."""
    rr.init(recording_name, spawn=True)
    rr.send_blueprint(rrb.Blueprint(rrb.Spatial3DView(origin="/world", line_grid=False)))

    if colors is not None:
        rr.log("world/points", rr.Points3D(pts, colors=colors, radii=0.01))
    else:
        rr.log("world/points", rr.Points3D(pts, colors=[60, 180, 60], radii=0.01))

    for i, Ri, ti in zip(idx, R, t):
        C = -Ri.T @ ti  # camera center in world coords, C_i = -R_i^T t_i (slide 27)
        axis = Ri[2, :]  # camera's +z (optical axis), expressed in world coords
        color = [220, 30, 30] if i in first_pair else [30, 90, 220]
        rr.log(f"world/cameras/cam{i + 1}", rr.Points3D([C], colors=[[0, 0, 0]], labels=[str(i + 1)], radii=0.02))
        rr.log(f"world/cameras/cam{i + 1}/axis",
               rr.LineStrips3D([[C, C + 0.5 * axis]], colors=[color]))


def read_ply_points(path):
    """Reads a GePly binary export: xyz floats, optionally followed by rgb uchars."""
    with open(path, "rb") as f:
        header = b""
        while True:
            line = f.readline()
            header += line
            if line.strip() == b"end_header":
                break
        props = [l.split()[-1] for l in header.decode().splitlines() if l.startswith("property")]
        n = int(next(l for l in header.decode().splitlines() if l.startswith("element vertex")).split()[-1])
        has_color = "red" in props
        dtype = np.dtype([("xyz", "<f4", 3), ("rgb", "u1", 3)] if has_color else [("xyz", "<f4", 3)])
        data = np.fromfile(f, dtype=dtype, count=n)
    colors = data["rgb"] if has_color else None
    return data["xyz"], colors


def main():
    scene_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "data/scene_1"
    ply_name = sys.argv[2] if len(sys.argv) > 2 else "out_sparse.ply"

    pts, colors = read_ply_points(scene_dir / ply_name)
    print(f"{pts.shape[0]} points loaded from {ply_name}"
          f"{' (with color)' if colors is not None else ' (no color stored)'}")

    cams = np.load(scene_dir / "cameras.npz")
    idx, R, t, first_pair = cams["idx"], cams["R"], cams["t"], cams["first_pair"]
    print(f"{len(idx)} camera poses loaded from cameras.npz")

    log_reconstruction(pts, colors, idx, R, t, first_pair)


if __name__ == "__main__":
    main()

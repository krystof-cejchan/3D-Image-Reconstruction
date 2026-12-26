# 3D reconstruction of a portal from 12 photos

From 12 calibrated photographs to a dense, colored point cloud of about 2 million points: epipolar geometry, structure from motion and stereo matching. Term project for the 3D Computer Vision course at CTU FEE in Prague.

![Virtual camera moving around the dense point cloud](docs/dense_orbit.gif)

## Input

Scene 1 of the course dataset: 12 photos (2816 × 1880 px) of one portal, taken from 4 positions at 3 height levels. The calibration matrix `K` is shared by all views and known. Tentative point matches between image pairs are given, and some of them are wrong.

![The 12 input photos](docs/input_views.jpg)

## How it works

| Phase | Script | Input | Output |
|---|---|---|---|
| 1. Epipolar geometry | `phase1.py` | matches of one image pair | relative pose, inliers |
| 2. Cameras and sparse cloud | `phase2.py` | matches of all pairs | `cameras.npz`, `out_sparse.ply` |
| 3. Dense stereo | `phase3.py` | images and phase 2 output | `out_dense.ply` |

### Phase 1: epipolar geometry of an image pair

RANSAC estimates the essential matrix **E** between two views:

1. Sample 5 matches and compute the candidate matrices with the 5-point solver.
2. Decompose each **E** into a rotation and translation, keeping the one that puts the sampled points in front of both cameras.
3. Count the matches with Sampson error below 2 px, and stop once the adaptive RANSAC bound is reached.

| Views | Tentative matches | Inliers |
|---|---:|---:|
| 01–02 | 2128 | 1652 (78 %) |
| 01–05 | 4004 | 3231 (81 %) |
| 01–09 | 2831 | 2185 (77 %) |
| 05–09 | 3276 | 2717 (83 %) |

Matches for views 01–02, drawn from the position in one image to the position in the other. Inliers are red, outliers black:

![Inlier and outlier matches](docs/needlemap_01_02.jpg)

A subset of the inliers with their epipolar lines. Each point should lie on the line of the same color:

![Epipolar lines](docs/epilines_01_02.jpg)

### Phase 2: all cameras and a sparse cloud

The pair 01–02 is refined by minimizing the Sampson error, and its inliers are triangulated into the first 3D points. The other cameras are then added one at a time:

1. Pick the camera with the most tentative matches to existing 3D points.
2. Estimate its pose by P3P inside RANSAC (3 px reprojection threshold).
3. Refine the pose by minimizing the reprojection error.
4. Triangulate new points with the cameras already in place. Keep those in front of both cameras and seen under an angle of at least 1°.

All 12 cameras are joined, giving 23,158 points. Red marks the initial pair and blue the added cameras:

![Cameras being added one by one](docs/camera_gluing.gif)

<details>
<summary>P3P inliers for each added camera</summary>

| Order | View | Tentative 2D–3D matches | Inliers |
|---:|---|---:|---:|
| 1 | 06 | 1196 | 1096 (92 %) |
| 2 | 10 | 2510 | 2195 (87 %) |
| 3 | 05 | 3114 | 2440 (78 %) |
| 4 | 09 | 3344 | 2425 (73 %) |
| 5 | 07 | 1559 | 424 (27 %) |
| 6 | 03 | 1763 | 723 (41 %) |
| 7 | 11 | 3324 | 2230 (67 %) |
| 8 | 04 | 3516 | 1288 (37 %) |
| 9 | 08 | 4018 | 1482 (37 %) |
| 10 | 12 | 4952 | 1946 (39 %) |

The script prints 0-based camera indices, so view 06 appears as `camera 5`.

</details>

### Phase 3: dense stereo

All 17 neighboring pairs in the 3 × 4 camera grid are used, 9 horizontal and 8 vertical. For each pair:

1. **Rectify** the images so that corresponding points share a row. Vertical pairs end up rotated by roughly 90°.
2. **Match** them with OpenCV's StereoSGBM. The disparity range comes from projecting the sparse cloud into the pair.
3. **Triangulate** every valid pixel using the original cameras. Drop points behind a camera, too far away, or seen under an angle below 1.5°.

The 10.7 million raw points are then averaged on a voxel grid, and voxels with a single point are dropped. Each remaining point gets the median color over the views it projects into.

Rectified pair 01–02, with red lines marking shared rows:

![Rectified horizontal pair](docs/rectified_01_02.jpg)

Disparity of the horizontal pair 01–02 and the vertical pair 05–09. Black pixels have no valid match:

| 01–02 | 05–09 |
|---|---|
| ![Disparity 01–02](docs/disparity_01_02.jpg) | ![Disparity 05–09](docs/disparity_05_09.jpg) |

## Result

![Front view of the dense cloud](docs/dense_front.jpg)

The dense cloud with all 12 estimated cameras:

![Dense cloud with cameras](docs/dense_cameras.jpg)

**Known limitations**

- There is no bundle adjustment over all cameras, so each pose is refined only once, when its camera is added.
- Visibility is not checked for occlusion when colors are collected.
- Sky, foliage and pavement are sparse or noisy.
- The scale is arbitrary: one unit is the distance between cameras 01 and 02.

## Running it

### 1. Get the course files

These files come from the course and are not included in the repository. Put them at the following paths:

| Path | Contents |
|---|---|
| `corresp.py`, `ge.py`, `p3p.py` | correspondence bookkeeping, PLY export, P3P solver |
| `third_party/p5-1.0/` | 5-point solver, a C++ extension |
| `data/scene_1/images/` | `01.jpg` to `12.jpg` |
| `data/scene_1/corresp/` | keypoints `u_*.txt` and matches `m_*_*.txt` |

### 2. Install

Tested with Python 3.12 on Linux. Building the 5-point solver needs a C++ compiler.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install ./third_party/p5-1.0
```

### 3. Run

```bash
python phase1.py 01 02   # any pair of views
python phase2.py         # about 15 s
python phase3.py         # about 2 min
```

Results and figures are written to `data/scene_1/`. Phases 2 and 3 also open the [Rerun](https://rerun.io) viewer; disable it with `--no-rerun`. In phases 1 and 2, `--no-show` disables the plot windows. Use `--help` to list the thresholds and other parameters.

### View the result only

The finished clouds and camera poses are in the repository, so this works without the course files:

```bash
pip install numpy rerun-sdk
python view_ply.py data/scene_1 out_dense.ply
```

The `.ply` files also open in MeshLab or CloudCompare.

## Files

```
phase1.py       essential matrix RANSAC, match and epipolar line plots
phase2.py       camera gluing and sparse cloud
phase3.py       stereo matching, fusion, coloring, rendering
rectify.py      stereo rectification
toolbox_tp.py   triangulation, E decomposition, Sampson error, point filtering
view_ply.py     Rerun viewer for the saved clouds and cameras
make_gifs.py    renders the animations in this README
data/scene_1/   calibration, camera poses, point clouds
docs/           README images
```

## Credits

The dataset, `corresp.py`, `ge.py`, `p3p.py` and the `p5` solver were provided by the course. The first two modules are by Martin Matoušek, and the P3P code is © Center for Machine Perception, CTU FEE.

# openlixel

Open-source, Linux-native, GPU-accelerated processing of **XGRIDS Lixel `.xbin` scans**
(Lixel Kity K1: Livox MID-360 lidar + IMU + two fisheye cameras) into a cleaned,
coloured **LAS/LAZ point cloud**, plus optional mesh and 360° panoramas.

```
python -m openlixel run SCAN.xbin -o WORKDIR            # -> WORKDIR/output/map.las
```

No vendor code is used anywhere. The `.xbin` container is read by a clean-room parser
written from the file format alone (`openlixel/xbin.py`), and every processing step is
an established open-source method.

## Pipeline

| # | Stage | What it does | Method | GPU |
|---|-------|--------------|--------|-----|
| 1 | `ingest` | `.xbin` → lidar (body frame), calibrated IMU, camera frames, calibration | clean-room XBAG parser (numba) | – |
| 2 | `images` | camera validity masks; people/vehicle masks; optional face/plate blur | image statistics + calibrated FOV; **YOLO11x-seg** | ✅ |
| 3 | `slam` | LiDAR-inertial odometry, sub-mapping, loop closure, global optimisation | **GLIM** (VGICP-GPU + iSAM2) | ✅ |
| 4 | `mapbuild` | every point placed at the pose of its own timestamp (de-skew) | per-point slerp | ✅ |
| 5 | `dynamic` | removes moving objects | **DUFOMap** ray casting | – |
| 6 | `filter` | noise removal + ground classification | voxel density + statistical outlier removal (GPU kNN), progressive morphological ground filter | ✅ |
| 7 | `denoise` | removes lidar range noise from surfaces, keeps edges | weighted local-plane projection, strength set by surface variation | ✅ |
| 8 | `sfm` | refines camera poses against image evidence (optional) | **COLMAP** GPU SIFT on pinhole-rectified frames, triangulation with lidar poses fixed, per-image robust PnP | ✅ |
| 9 | `colorize` | RGB per point, occlusion aware, exposure balanced | kb4 projection, depth buffer, log-domain gain solve, multi-view blending | ✅ |
| 10 | `upsample` | fills sparse planar areas (optional, `--only upsample`) | PCA plane sampling | ✅ |
| 11 | `georef` | real-world coordinates from RTK fixes (skipped without GNSS) | robust 4-DoF fit of antenna track to UTM/EPSG | – |
| 12 | `export` | LAS 1.4 (format 7) / LAZ + 1 cm thinned copy + trajectory | laspy / lazrs | ✅ |
| 13 | `mesh` | coloured triangle mesh (optional) | sparse TSDF from lidar rays + marching cubes | ✅ |
| 14 | `pano` | gravity-levelled 360° equirectangular panoramas (optional) | dual-fisheye stitching | ✅ |
| – | `fuse` | merges several processed scans | yaw search + FFT BEV correlation, robust ICP | ✅ |

Core stages run by default; `--extras` adds `sfm`, `mesh`, `pano`.
Each stage writes to `WORKDIR/NN_stage/` and is skipped on re-runs unless its settings
or its inputs changed, so you can tweak one stage and re-run cheaply.

## Usage

```bash
# full run on a GPU node of a PBS cluster (submit from the repository root)
qsub -v XBIN=/path/scan.xbin,OUT=/path/work,ARGS="--extras" jobs/openlixel.pbs

# interactive
env/bin/python -m openlixel run scan.xbin -o work --extras
env/bin/python -m openlixel run scan.xbin -o work --only colorize+export     # re-run part
env/bin/python -m openlixel run scan.xbin -o work --set colorize.window=1.0 --set export.format=laz
env/bin/python -m openlixel run scan.xbin -o work --set slam.engine=onboard  # use the K1's own trajectory
env/bin/python -m openlixel fuse work_a work_b -o fused                      # merge scans
env/bin/python -m openlixel info scan.xbin                                   # what is inside
env/bin/python -m openlixel run scan.xbin -o work --set denoise.preset=strong   # or =off
env/bin/python -m openlixel run scan.xbin -o work --set georef.crs_epsg=32643   # force a CRS
```

Evaluation tools (`tools/`):

* `compare_maps.py WORK REF.las`: nearest-neighbour agreement with another map (e.g. on-board).
* `compare_traj.py REF EST...`: ATE and drift between trajectories (ours, on-board, Lixel Studio).
* `crispness.py WORK name=traj|cloud ...`: wall/floor thickness, a ground-truth-free quality score.
* `render_compare.py WORK [--ref REF.las]`: renders coloured maps from real camera poses and
  scores them against the photos (use `--set colorize.holdout_every=10` for held-out photos).
* `preview.py MAP.las OUT`: top-down and side quick-look images.

All settings and defaults are in `openlixel/config.py`; override with `--config my.yaml`
(deep-merged) or `--set section.key=value`. Note `qsub -v` splits on commas, so use
`+` to separate stage lists inside `ARGS`.

Outputs (`WORKDIR/output/`): `map.las` (full density), `map_1cm.las`, `trajectory.txt`
(TUM: t x y z qx qy qz qw, IMU frame), `summary.json`, and with `--extras` `mesh.ply`
and `panoramas/`.

LAS classes: 1 unclassified, 2 ground (noise class 7 is dropped by default).

**Georeferencing**: with an RTK fix stream in the scan's `project_data/gnss.csv` (K1 format:
`timestamp,status,latitude,longitude,altitude,…`), status 4 (RTK fixed) records are matched
to the antenna position on the trajectory (lever arm from `extrinsic_rtk.yaml`) and the map
is written in UTM (zone picked automatically, or `georef.crs_epsg`) with the CRS embedded.
Verified on synthetic fixes (real 395 m trajectory, 1.5 cm noise, 5 % multipath outliers):
heading error 0.004°, worst position error 0.7 cm over a 147 m map. None of the test scans
contained GNSS data, so it has not been run on real RTK fixes yet.

## Setup

```bash
cp setup/site.env.example setup/site.env   # set the apptainer path if it is not on PATH
bash setup/install.sh     # python env, GLIM + COLMAP containers, model weights
```

* Python 3.12 venv in `env/` (torch cu126, numba, laspy, rosbags, ultralytics, dufomap,
  pypatchworkpp, scikit-image, …: `setup/requirements.txt`).
* Containers in `containers/`: `koide3/glim_ros2:jazzy_cuda12.5` and `colmap/colmap`
  (CUDA), unpacked to sandboxes because squashfuse is not available on this cluster.
  CUDA 12.5 images need NVIDIA driver ≥ 555 (cluster has 570).
* Compute nodes are offline: everything (weights included) is fetched on the login node.
* `setup/openssl-classic.cnf`: the bundled OpenSSL 3.5 offers post-quantum key shares that
  this network drops, so pip/downloads use classic TLS groups.

Without a GPU everything still runs (GLIM CPU modules, torch on CPU), only slower; use
`--device cpu`.

## Validation (scan `jjj_2026-11-19-114433`, 4.5 min, 36 m walk, 50 M points)

* `ingest` vs XGRIDS' own unpacker: identical point counts; xyz within 0.008 mm, point
  times within 0.24 µs, IMU within 1.6e-6, same 805 + 805 image timestamps.
* `slam` (GLIM) vs the scanner's on-board trajectory: ATE RMSE 4 mm over 36 m.
* Map vs the K1's on-board `map.las` (rigidly aligned via the trajectories, no ICP):
  median 3.3 mm, 99.8 % of points within 5 cm.

Further results (scans 2025-11-04-160511 and 2026-01-22-151115):

* Trajectory vs **Lixel Studio's optimised trajectory** (113 m closed loop): ATE RMSE 5 mm,
  loop closed to 3 mm. 395 m scan: ATE 1.9 cm vs the on-board trajectory (40 submaps).
* Map sharpness from the same raw points (`crispness.py`): GLIM trajectory 9.6 mm weighted
  wall thickness vs 10.2 mm (Studio) and 10.6 mm (on-board). `denoise` brings ours to ~4.9 mm
  (`strong`: ~3.3 mm) while edges and corners move ~1 mm.
* Colour vs 40 held-out photos (`render_compare.py`, mean |error| 0-255): multi-view blending
  20.9, single best view 22.0, the K1's own coloured map.las 21.8.

## Calibration conventions (from the `.xbin` config files)

* `extrinsic_imu_lidar.yaml` = T_imu_lidar; points are stored in the IMU/body frame.
* `extrinsic_camera_lidar.yaml` = T_cam0_lidar; `camera_1.camera_pose` = T_cam0_cam1;
  so T_imu_cam0 = T_imu_lidar · T_cam0_lidar⁻¹ and T_imu_cam1 = T_imu_cam0 · T_cam0_cam1.
* `imu.yaml` (imu_tk style): a = Ta·Ka·(a_raw − Ba), ω = Tg·Kg·(ω_raw − Bg);
  raw IMU values are zig-zag sint32 in units of 1e-4.
* Cameras: Kannala-Brandt kb4 fisheye (= OpenCV fisheye = COLMAP OPENCV_FISHEYE);
  `camera_left_main` = camera_0, `camera_right_main` = camera_1.

## Credits

GLIM (K. Koide et al.), DUFOMap (D. Duberg, Q. Zhang et al.), Patchwork++ (S. Lee et al.),
COLMAP (J. Schönberger), Ultralytics YOLO, rosbags, laspy. See each project for licences
(GLIM: MIT, DUFOMap: BSD-3, Patchwork++: BSD-2, COLMAP: BSD, Ultralytics: AGPL-3.0 — the
segmentation stage is optional if AGPL is a concern).

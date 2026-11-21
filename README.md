<div align="center">

# OpenLixel

**Open-source, GPU-accelerated processing for XGRIDS Lixel K1 scans on Linux.**<br>
Give it a `.xbin`, get back a cleaned, coloured, georeferenced LAS point cloud.<br>
No vendor software, no Windows.

![Linux](https://img.shields.io/badge/Linux-native-2ea44f?logo=linux&logoColor=white)
![CUDA](https://img.shields.io/badge/GPU-CUDA%2012-76b900?logo=nvidia&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.12-3776ab?logo=python&logoColor=white)
![Output](https://img.shields.io/badge/output-LAS%201.4%20%7C%20LAZ%20%7C%20PLY-orange)

<img src="docs/media/hero_orbit.gif" width="760" alt="Fly-around of a coloured OpenLixel map of an industrial hall">

<sub>A 9-minute, 395 m walk through an industrial hall with a Lixel Kity K1 (106 M lidar points), processed end to end by OpenLixel. The roof is cut away for the view.</sub>

</div>

---

## Highlights

|  | |
|---|---|
| 🎯 **Close to Lixel Studio** | Measured against Lixel Studio's own output: floor noise **4.35 mm (Studio 4.57 mm)**, trajectory within 5.3 mm of Studio's over 233 m, CAD-model fit 6.3 vs 5.8 mm ([full comparison](#vs-lixel-studio)) |
| 🔪 **Clean surfaces** | Best-measurement selection + edge-preserving denoising: walls 3× thinner than the raw scan, without distorting real shapes (checked against a CAD model) |
| 🎨 **Colour** | Multi-view blending with exposure balancing; colour error within ~3 % of Lixel Studio against real photos |
| ✨ **Gaussian splats** | Optional `--splat`: lidar-initialised 3D Gaussian Splatting (gsplat) in ~6 min, standard `.ply` for any splat viewer |
| 🚶 **Moving objects removed** | People, the operator and vehicles are detected in 3D (DUFOMap) and in images (YOLO11) and kept out of the map |
| ⚡ **Fast** | A 9-minute, 106 M-point scan, every stage included, in **6.8 min on one GPU** (stages run in parallel); everything also runs on CPU |
| 🌍 **Georeferenced** | RTK fixes put the map in UTM/EPSG coordinates (0.7 cm worst error on a synthetic test) |
| 🔓 **Fully open** | Clean-room `.xbin` reader plus GLIM, DUFOMap, COLMAP and YOLO; nothing from the vendor's software is used |

## Quick start

```bash
git clone git@github.com:artpark-hub/OpenLixel.git && cd OpenLixel
cp setup/site.env.example setup/site.env       # point at apptainer if it is not on PATH
bash setup/install.sh                          # Python env, GLIM + COLMAP containers, weights

env/bin/python -m openlixel run /data/scan.xbin -o work/          # -> work/output/map.las
env/bin/python -m openlixel run /data/scan.xbin -o work/ --extras # + camera refinement, mesh, 360 panoramas
env/bin/python -m openlixel run /data/scan.xbin -o work/ --splat  # + 3D Gaussian splat (output/splat.ply)
```

On a PBS cluster: `qsub -v XBIN=/data/scan.xbin,OUT=/data/work,ARGS="--extras" jobs/openlixel.pbs`.

## Architecture

```mermaid
flowchart LR
    X[(".xbin<br/>K1 scan")] --> IN["<b>1 ingest</b><br/>clean-room parser"]
    IN --> IMG["<b>2 images</b><br/>lens masks · YOLO11<br/>people & vehicles"]
    IN --> SL["<b>3 slam</b><br/>GLIM · GPU LiDAR-inertial<br/>loop closure"]
    SL --> MB["<b>4 mapbuild</b><br/>per-point de-skew"]
    MB --> DY["<b>5 dynamic</b><br/>DUFOMap"]
    DY --> FI["<b>6 filter</b><br/>outliers · ground"]
    FI --> DN["<b>7 denoise</b><br/>best-measurement selection<br/>edge-preserving smoothing"]
    IMG --> SF["<b>8 sfm</b> ·opt<br/>COLMAP refine"]
    SL --> SF
    DN --> CO["<b>9 colorize</b><br/>multi-view blend<br/>exposure balance"]
    SF --> CO
    IMG --> CO
    SL --> GE["<b>11 georef</b><br/>RTK → UTM"]
    CO --> EX["<b>12 export</b>"]
    GE --> EX
    EX --> LAS[("map.las<br/>map_1cm.las")]
    EX --> ME["<b>13 mesh</b> ·opt<br/>GPU TSDF"]
    IMG --> PA["<b>14 pano</b> ·opt<br/>360° stitching"]
    CO --> SP["<b>15 splat</b> ·opt<br/>gsplat 3DGS<br/>lidar-initialised"]

    classDef gpu fill:#1f6f3f,stroke:#3fb950,color:#fff
    classDef cpu fill:#30363d,stroke:#8b949e,color:#fff
    classDef io fill:#0d419d,stroke:#58a6ff,color:#fff
    class IMG,SL,MB,FI,DN,SF,CO,ME,PA,SP gpu
    class IN,DY,GE,EX cpu
    class X,LAS io
```

<sub>Green: GPU stages. Every stage writes to `WORKDIR/NN_stage/` and is skipped on re-runs unless its settings or inputs changed, so you can tweak one step and re-run in seconds. GLIM and COLMAP run from their official CUDA containers via apptainer; the rest is Python/PyTorch.</sub>

| # | Stage | What it does | Method |
|---|-------|--------------|--------|
| 1 | `ingest` | `.xbin` → lidar, calibrated IMU, camera frames, calibration | clean-room XBAG parser (numba) |
| 2 | `images` | lens/body masks; people & vehicle masks; optional face/plate blur | image statistics + calibrated FOV; **YOLO11x-seg** |
| 3 | `slam` | LiDAR-inertial odometry, loop closure, global optimisation, then joint lidar bundle adjustment | **GLIM** (VGICP-GPU + iSAM2) + GPU plane adjustment (`lidar_ba.py`) |
| 4 | `mapbuild` | every point placed at the pose of its own timestamp | per-point slerp de-skew |
| 5 | `dynamic` | removes moving objects | **DUFOMap** ray casting |
| 6 | `filter` | noise removal + ground classification | GPU density & kNN outlier tests, progressive morphological filter |
| 7 | `denoise` | keeps the best (closest-range) measurements, then smooths surfaces while keeping edges | per-voxel range selection; local-plane projection weighted by surface variation |
| 8 | `sfm` | refines camera poses against the images *(optional)* | **COLMAP** GPU SIFT, triangulation with lidar poses fixed, per-image PnP |
| 9 | `colorize` | RGB per point, occlusion aware | kb4 projection, depth buffer, log-domain exposure gains, multi-view blending |
| 10 | `upsample` | fills sparse planar areas *(optional, rarely needed)* | PCA plane sampling |
| 11 | `georef` | real-world coordinates from RTK *(skipped without GNSS)* | robust 4-DoF fit of the antenna track |
| 12 | `export` | LAS 1.4 / LAZ + 1 cm copy + trajectory | laspy / lazrs |
| 13 | `mesh` | coloured triangle mesh *(optional)* | sparse GPU TSDF + marching cubes |
| 14 | `pano` | gravity-levelled 360° panoramas *(optional)* | dual-fisheye stitching |
| 15 | `splat` | 3D Gaussian Splatting *(optional, `--splat`)* | **gsplat**, lidar-initialised, standard densification, per-image exposure |
| – | `fuse` | merges several processed scans | yaw search + FFT correlation, robust ICP |

## Results

All numbers below come from real K1 scans and are reproducible with the scripts in [`tools/`](tools).

### vs Lixel Studio

Measured on a 12-minute, 233 m scan (`bsse_lab`) for which we have **Lixel Studio's own
processed output**. All maps are brought into one frame through their trajectories
(`tools/vs_reference.py`); colour is scored by rendering each map from 30 real camera poses
and comparing with the photos (`tools/render_compare.py`).

| Measure | OpenLixel | Lixel Studio | K1 on-board |
|---|---|---|---|
| Trajectory difference from Studio (RMSE) | 5.3 mm | — | 4.6 mm |
| Map agreement with Studio (median NN) | **6.8 mm** | — | 8.4 mm |
| Coverage of Studio's points (< 5 cm) | 99.3 % | — | 99.7 % |
| Floor noise (std per 1 m tile) | **4.35 mm** | 4.57 mm | 11.9 mm |
| Wall thickness (median / weighted) | 3.0 / 6.5 mm | **0.9 / 4.7 mm** | 10.2 / 11.7 mm |
| Fit to a CAD model of a lab robot (median / < 1 cm) | 6.3 mm / 62.4 % | **5.8 mm / 63.0 %** | 7.4 mm / 57.7 % |
| Colour error vs photos (0–255) | 23.5 | **22.6** | – |

Our floor is flatter than Studio's, our map agrees with Studio's better than the scanner's
own map does, the trajectory is as close to Studio's as the on-board one, and the CAD fit is
within 0.5 mm; Studio still produces thinner walls and ~4 % better colour.
Two lessons from closing the gap: smoothing harder makes walls thinner but *distorts* real
shapes (the CAD fit gets worse), whereas **keeping only the closest-range measurement of
each surface** improves every measure at once.

### Gaussian splats

<img src="docs/media/splat_vs_photo.jpg" alt="Held-out photo and OpenLixel Gaussian splat render from the same pose">

`--splat` trains a 3D Gaussian Splatting model with [gsplat](https://github.com/nerfstudio-project/gsplat)
from the fisheye frames (rectified to perspective views on the GPU, people masked), starting
from the coloured lidar map, and writes a standard 3DGS `.ply` (SuperSplat and other viewers).

| Scan | Held-out PSNR / SSIM | Gaussians | Training (one H200) |
|---|---|---|---|
| lab, 233 m (`bsse_lab`) | 23.2 dB / 0.80 | 1.4 M | 6 min |
| lab, all frames, 50k iterations (`--set splat.every=1 --set splat.iters=50000`) | 23.6 dB / 0.81 | 1.2 M | 9.5 min |
| industrial hall, 395 m | 23.9 dB / 0.78 | 1.2 M | 5.7 min |

Standard 3DGS densification beat gsplat's MCMC strategy here: MCMC relocation pulled
Gaussians off the lidar surfaces and quality fell during training. Known limits: floor
texture near the camera is soft (the lidar barely sees the floor there) and distant regions
are blurrier. A Lixel Studio LCC export of the same scan would allow a direct comparison.

### Trajectory accuracy vs Lixel Studio

<img src="docs/media/trajectory_vs_studio.png" alt="OpenLixel, K1 on-board and Lixel Studio trajectories overlaid, and their deviation over time">

On a 113 m closed loop, OpenLixel's GLIM trajectory and the K1's on-board trajectory both
stay within **5 mm RMSE** of Lixel Studio's final optimised trajectory, and the loop closes
to 3 mm. On a 395 m walk (40 submaps) OpenLixel stays within **1.9 cm** of the on-board
trajectory.

| Scan | Path | vs Lixel Studio | vs K1 on-board | Map vs on-board `map.las` |
|---|---|---|---|---|
| room, 2026-11-19 | 36 m | – | 6 mm | 3.2 mm median, 99.9 % < 5 cm |
| lab, short, 2025-11-04 | 13 m | – | 7 mm | 5.2 mm median, 97.6 % < 5 cm |
| lab, loop, 2025-11-04 | 113 m | **5 mm** | 8 mm | – |
| hall, 2026-01-22 | 395 m | – | 19 mm | 16 mm median, 95.6 % < 5 cm |

### Sharper surfaces

<table><tr>
<td width="42%"><img src="docs/media/denoise_toggle.gif" alt="Wall slice toggling between raw lidar and denoised"></td>
<td>

A 4 × 4 m horizontal slice through walls and furniture, 1 m above the floor.
The MID-360's range noise makes walls ~1.5 cm thick. `denoise` first keeps, for every
10 cm cell, only the measurements taken from close to the nearest range that cell was seen
from (far, noisier repeats are dropped; cells seen only from far keep their points), then
projects points onto their local surface **only where the surface is flat**, so corners and
small objects keep their shape. Measured on `bsse_lab` against a CAD model of a lab robot:

| | walls (median / weighted)* | floor noise | CAD fit (median) |
|---|---|---|---|
| raw | 12.0 / 12.8 mm | 15.0 mm | 7.7 mm |
| smoothing only | 7.7 / 8.4 mm | 9.5 mm | 7.7 mm |
| smoothing, `strong` preset | 3.5 / 6.3 mm | 7.7 mm | 8.7 mm ✗ |
| **selection + smoothing (default)** | **3.4 / 6.7 mm** | **4.6 mm** | **6.7 mm** |
| Lixel Studio | 0.9 / 4.6 mm | 4.6 mm | 5.8 mm |

<sub>*plane thickness over 0.25 m cells (`tools/crispness.py`). Stronger smoothing thins walls but distorts real shapes (worse CAD fit); selection improves everything at once.</sub>
</td></tr></table>

### Colour

<img src="docs/media/colour_compare.jpg" alt="Held-out photo, OpenLixel render and K1 on-board map render from the same viewpoint">

The coloured maps are rendered from the exact pose of photos that were **held out** of
colouring and compared pixel by pixel (`tools/render_compare.py`, 40 photos, people masked):

| Map | mean colour error (0–255) |
|---|---|
| **OpenLixel** (multi-view blending + exposure balancing) | **20.9** |
| K1 on-board `map.las` | 21.8 |
| OpenLixel, single best view per point | 22.0 |

<sub>People are blurred in this README; in the pipeline that is `--set images.anonymize=true`.</sub>

### Moving objects removed

<img src="docs/media/dynamic_removal.jpg" alt="Map in grey with removed moving-object points in red">

DUFOMap ray-casts every scan; anything that occupied space that was later seen empty is a
moving object. On the hall scan that is 1 M points (red), mostly the operator's legs
following the scanner and passers-by. In the images, YOLO11 masks people and vehicles so
they never paint the map.

### 360° panoramas and floor plans

<table><tr>
<td width="50%"><img src="docs/media/panorama_pan.gif" alt="Panning across a 360 degree panorama"><br><sub>Gravity-levelled 360° panorama stitched from the two fisheyes (`--extras`).</sub></td>
<td width="50%"><img src="docs/media/floorplan_hall.jpg" alt="Top-down floor plan of the hall"><br><sub>Top-down view of the hall map below 2.5 m (`tools/preview.py`): straight walls over its full length, floor markings in colour.</sub></td>
</tr></table>

### Performance

Hall scan (9.1 min walk, 106 M lidar points), **every stage including the extras**, one NVIDIA H200, 32 CPU cores:

| | wall clock |
|---|---|
| sequential (first version) | 20.6 min |
| **OpenLixel now** | **6.8 min** |

Independent stages run at the same time: image segmentation alongside SLAM, COLMAP alongside
the map → dynamic → filter → denoise chain, panoramas as soon as SLAM finishes, mesh alongside
export. The critical path is now ingest → SLAM → map chain → colour → export.

| Stage | sequential | now | what changed |
|---|---|---|---|
| sfm | 531 s | 85 s *(in parallel)* | 4096 SIFT features, 6 neighbours, capped RANSAC |
| pano | 139 s | 22 s *(in parallel)* | GPU seam fill, async writes |
| mesh | 49 s | 26 s *(in parallel)* | fewer GPU hash merges, parallel marching cubes |
| colorize | 160 s* | 81 s | visibility computed once and cached; exposure from every 3rd image |
| ingest | 56 s | 37 s | both camera streams decoded concurrently |

<sub>*with multi-view blending before caching. `--set parallel=1` restores one-stage-at-a-time execution (useful on small GPUs); everything also runs with `--device cpu`.</sub>

## Limitations and roadmap

* **Trajectory:** a joint lidar bundle adjustment (plane adjustment over all frames, on the
  GPU) brought our trajectory to 5.3 mm from Studio's (GLIM alone: 6.8 mm; on-board: 4.6 mm).
  Mapping the same raw points, walls are still slightly thicker with our poses (13.2 mm) than
  with Studio's (11.9 mm); stronger BA settings did not change this, so the rest is likely
  intra-sweep motion or lidar intrinsic calibration.
* **Surface thickness:** Studio still has thinner walls (4.7 vs 6.5 mm weighted). Edge-aware
  smoothing (`--set denoise.preset=sharp`) gets to 5.4 mm and a 3.9 mm floor, at a small cost
  in shape fidelity, so it is optional.
* **Georeferencing** is verified only on synthetic RTK fixes; none of the test scans had GNSS.
* **Ground classification** depends on the lidar seeing the floor (weak in small rooms).
* **Not implemented:** a GUI, control points, measurement tools and Lixel's LCC splat format
  (we write standard 3DGS `.ply`). CloudCompare and SuperSplat open our outputs directly.

## Usage

```bash
env/bin/python -m openlixel run scan.xbin -o work --only colorize+export       # re-run part of it
env/bin/python -m openlixel run scan.xbin -o work --set export.format=laz       # any setting
env/bin/python -m openlixel run scan.xbin -o work --set denoise.preset=strong   # or =off
env/bin/python -m openlixel run scan.xbin -o work --set images.anonymize=true   # blur people in outputs
env/bin/python -m openlixel run scan.xbin -o work --set slam.engine=onboard     # use the K1's own trajectory
env/bin/python -m openlixel run scan.xbin -o work --device cpu                  # no GPU
env/bin/python -m openlixel fuse work_a work_b -o fused                         # merge overlapping scans
env/bin/python -m openlixel run scan.xbin -o work --set export.e57=true        # also write map.e57
env/bin/python -m openlixel info scan.xbin                                      # what is inside a scan
env/bin/python -m openlixel report work                                         # (re)write work/output/report.html
```

All settings and defaults live in [`openlixel/config.py`](openlixel/config.py); override with
`--config my.yaml` (deep-merged) or `--set section.key=value`. `qsub -v` splits values on
commas, so separate stage lists with `+` inside `ARGS`.

**Outputs** (`WORKDIR/output/`): `map.las` (LAS 1.4 point format 7 with RGB, intensity, GPS
time and classification), `map_1cm.las`, optional `map.e57`, `trajectory.txt` (TUM format, IMU
frame), `summary.json`, **`report.html`** (a self-contained processing report: scan and device,
per-stage results, accuracy indicators, timings, trajectory and preview images), and with
`--extras` / `--splat` also `mesh.ply`, `panoramas/` and `splat.ply`.
LAS classes: 1 unclassified, 2 ground (noise is dropped by default).

**Georeferencing**: if the scan folder has the K1's `project_data/gnss.csv`, RTK-fixed records
are matched to the antenna position on the trajectory (lever arm from `extrinsic_rtk.yaml`)
and the map is written in UTM (zone chosen automatically, or `georef.crs_epsg`) with the CRS
embedded. Verified on synthetic fixes from a real 395 m trajectory (1.5 cm noise, 5 %
multipath outliers): heading error 0.004°, worst position error 0.7 cm. Not yet tried on
real RTK data.

## Evaluation tools

| Tool | Purpose |
|---|---|
| `tools/compare_maps.py WORK REF.las` | nearest-neighbour agreement with another map |
| `tools/compare_traj.py REF EST…` | ATE and drift between trajectories (ours, on-board, Lixel Studio) |
| `tools/crispness.py WORK name=traj\|cloud…` | wall thickness: a quality score that needs no ground truth |
| `tools/render_compare.py WORK [--ref REF.las]` | renders coloured maps from real camera poses and scores them against photos |
| `tools/preview.py MAP.las OUT` | top-down and side quick-look images |
| `tools/make_media.py` | regenerates the figures in this README |

## Setup details

* Python 3.12 venv in `env/` with torch (CUDA 12.6), numba, laspy, rosbags, ultralytics,
  dufomap, pypatchworkpp, scikit-image, pyproj ([`setup/requirements.txt`](setup/requirements.txt)).
* Containers in `containers/`: `koide3/glim_ros2:jazzy_cuda12.5` and `colmap/colmap` (CUDA),
  unpacked to sandboxes so they start instantly where squashfuse is unavailable. CUDA 12.5
  images need NVIDIA driver ≥ 555.
* Offline compute nodes are fine: `setup/install.sh` fetches everything (weights included) on
  a machine with internet.
* [`setup/openssl-classic.cnf`](setup/openssl-classic.cnf): some networks drop OpenSSL 3.5's
  post-quantum TLS handshakes; pip and downloads then use classic key exchange.

<details>
<summary><b>Calibration conventions</b> (from the config files inside the <code>.xbin</code>)</summary>

* `extrinsic_imu_lidar.yaml` = T_imu_lidar; points are stored in the IMU/body frame.
* `extrinsic_camera_lidar.yaml` = T_cam0_lidar; `camera_1.camera_pose` = T_cam0_cam1, so
  T_imu_cam0 = T_imu_lidar · T_cam0_lidar⁻¹ and T_imu_cam1 = T_imu_cam0 · T_cam0_cam1.
* `imu.yaml` (imu_tk style): a = Ta·Ka·(a_raw − Ba), ω = Tg·Kg·(ω_raw − Bg); raw IMU values are
  zig-zag sint32 in units of 1e-4.
* Cameras: Kannala–Brandt kb4 fisheye (= OpenCV fisheye = COLMAP `OPENCV_FISHEYE`);
  `camera_left_main` = camera_0, `camera_right_main` = camera_1.
* `extrinsic_rtk.yaml`: `xyz_default` (or `xyz_custom`) is the RTK antenna position in the IMU frame.

</details>

<details>
<summary><b>Ingest validation</b> against XGRIDS' own unpacker</summary>

Identical point counts (50,031,372 on the test scan); xyz within 0.008 mm, per-point times
within 0.24 µs, IMU within 1.6e-6, the same 805 + 805 camera frames with identical timestamps.

</details>

## Credits

OpenLixel stands on excellent open-source work: [GLIM](https://github.com/koide3/glim)
(K. Koide et al., MIT), [DUFOMap](https://github.com/KTH-RPL/dufomap) (D. Duberg, Q. Zhang
et al., BSD-3), [COLMAP](https://github.com/colmap/colmap) (J. Schönberger, BSD),
[Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0),
[Patchwork++](https://github.com/url-kaist/patchwork-plusplus) (BSD-2),
[rosbags](https://gitlab.com/ternaris/rosbags), [laspy](https://github.com/laspy/laspy) and
[PyTorch](https://pytorch.org). The people/vehicle segmentation stage is optional
(`--set images.segment=false`) if the AGPL licence of Ultralytics is a concern.

*Lixel, Lixel Kity K1 and Lixel Studio are products of XGRIDS. OpenLixel is an independent
project and is not affiliated with or endorsed by XGRIDS.*

## License

OpenLixel is released under the [Apache License 2.0](LICENSE). It calls third-party tools
under their own licences (listed under Credits); the optional people/vehicle segmentation
uses Ultralytics YOLO, which is AGPL-3.0 — disable it with `--set images.segment=false` if
that matters for your use.

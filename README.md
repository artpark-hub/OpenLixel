<div align="center">

# OpenLixel

**Open-source, GPU-accelerated processing for XGRIDS Lixel K1 scans on Linux.**<br>
Give it a `.xbin`, get back a cleaned, coloured, georeferenced LAS point cloud,<br>
plus a shareable web viewer, 3D Tiles, Gaussian splats and an OpenUSD scene.<br>
No vendor software, no Windows.

![Linux](https://img.shields.io/badge/Linux-native-2ea44f?logo=linux&logoColor=white)
![CUDA](https://img.shields.io/badge/GPU-CUDA%2012-76b900?logo=nvidia&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.12-3776ab?logo=python&logoColor=white)
![Output](https://img.shields.io/badge/output-LAS%20%7C%20E57%20%7C%203D%20Tiles%20%7C%20SPZ%20%7C%20USD-orange)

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
| ✨ **Gaussian splats** | Optional `--splat`: lidar-initialised 3D Gaussian Splatting (gsplat) in ~6 min, written as PLY, SPZ and OpenUSD ([honest comparison with XGRIDS](#gaussian-splats)) |
| 🚶 **Moving objects removed** | People, the operator and vehicles are detected in 3D (DUFOMap) and in images (YOLO11) and kept out of the map |
| ⚡ **Fast** | A 9-minute, 106 M-point scan, every stage included, in **6.8 min on one GPU**. With several GPUs, each running stage gets its own, and batches of scans spread over a cluster. Everything also runs on CPU |
| 🌍 **Georeferenced** | RTK fixes or surveyed control points put the map in UTM/EPSG coordinates, with the projection's scale factor included |
| 🌐 **Share it** | Every run ends with a web viewer: streamed point cloud, Gaussian splat, mesh, 360° photos, distance / height / area measurement, clip box and floor-plan slice. It runs from any web host ([below](#share-and-interoperate)) |
| ✂️ **Edit on the cluster** | Served from the cluster, the viewer measures volume on the full map. Delete, keep or re-classify regions, applied to every output by a GPU job in about 30 s |
| 🔗 **Open formats** | OGC **3D Tiles** (Cesium, Unreal/Unity), **SPZ** + PLY splats (SuperSplat, Spark, LCC Studio import), **OpenUSD** with the native Gaussian-splat schema (Omniverse, Isaac Sim), E57 |
| 🔓 **Fully open** | Clean-room `.xbin` reader plus GLIM, DUFOMap, COLMAP and YOLO; nothing from the vendor's software is used |

## Quick start

```bash
git clone git@github.com:artpark-hub/OpenLixel.git && cd OpenLixel
cp setup/site.env.example setup/site.env       # point at apptainer if it is not on PATH
bash setup/install.sh                          # Python env, GLIM + COLMAP containers, weights

env/bin/python -m openlixel run /data/scan.xbin -o work/          # -> work/output/map.las
env/bin/python -m openlixel run /data/scan.xbin -o work/ --extras # + camera refinement, mesh, 360 panoramas
env/bin/python -m openlixel run /data/scan.xbin -o work/ --splat  # + 3D Gaussian splat (output/splat.ply/.spz)
env/bin/python -m openlixel serve work/ --edit                    # viewer at http://127.0.0.1:8000 (+ volume, edits)
```

On a PBS cluster: `qsub -v XBIN=/data/scan.xbin,OUT=/data/work,ARGS="--extras" jobs/openlixel.pbs`
(4 GPUs by default), or `jobs/submit_batch.sh OUT_ROOT a.xbin b.xbin ... -- --extras --splat` for many scans.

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
    EX --> PU["<b>16 publish</b><br/>web viewer · 3D Tiles<br/>SPZ · OpenUSD"]
    ME --> PU
    SP --> PU
    PU --> WEB[("web/ · tiles<br/>splat.spz · scene.usdc")]

    classDef gpu fill:#1f6f3f,stroke:#3fb950,color:#fff
    classDef cpu fill:#30363d,stroke:#8b949e,color:#fff
    classDef io fill:#0d419d,stroke:#58a6ff,color:#fff
    class IMG,SL,MB,FI,DN,SF,CO,ME,PA,SP gpu
    class IN,DY,GE,EX,PU cpu
    class X,LAS,WEB io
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
| 11 | `georef` | real-world coordinates from RTK *(skipped without GNSS)*; control points via `openlixel georef` | robust 4-DoF fit + the projection's scale factor |
| 12 | `export` | LAS 1.4 / LAZ + 1 cm copy + trajectory | laspy / lazrs |
| 13 | `mesh` | coloured triangle mesh *(optional)* | sparse GPU TSDF + marching cubes |
| 14 | `pano` | gravity-levelled 360° panoramas *(optional)* | dual-fisheye stitching |
| 15 | `splat` | 3D Gaussian Splatting *(optional, `--splat`)* | **gsplat**, lidar-initialised, standard densification, per-image exposure |
| 16 | `publish` | web viewer, 3D Tiles, SPZ, OpenUSD scene, web panoramas (reads only `output/`) | octree LOD tiler, SPZ encoder, usd-core |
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
| Trajectory difference from Studio (RMSE) | 5.2 mm | — | 4.6 mm |
| Map agreement with Studio (median NN) | **6.6 mm** | — | 8.4 mm |
| Coverage of Studio's points (< 5 cm) | 99.3 % | — | 99.7 % |
| Floor noise (std per 1 m tile) | **3.86 mm** | 4.57 mm | 11.9 mm |
| Wall thickness (median / weighted) | 2.0 / 6.0 mm | **0.9 / 4.6 mm** | 10.2 / 11.7 mm |
| Fit to a CAD model of a lab robot (median / < 1 cm) | 6.5 mm / 60.8 % | **5.8 mm / 63.0 %** | 7.4 mm / 57.7 % |
| Colour error vs photos (0–255) | 23.5 | **22.6** | – |

The biggest single step was trajectory *rate*: SLAM gives one pose per 100 ms sweep, and
interpolating between them misses a median 0.12° of hand motion. Integrating the IMU's gyro
between the optimised poses (`imu_densify.py`, 200 Hz) makes raw maps exactly as crisp as maps
built with Studio's own 200 Hz trajectory (wall thickness 10.4 mm for both, 12.9 mm before).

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

Each photo also gets a small learned pose correction during training: about 0.1° and 7 mm
per photo on the lab scan. That sharpened the splat measurably.

**vs XGRIDS.** The same lab scan was also trained in XGRIDS LCC Studio / CyberColor 2.7
and exported as LCC2 + SPZ. Both splats were rendered from the 431 views held out from our
training, then scored against the real photos. Each render was registered to its photo
first, so camera-calibration differences don't decide the result.

| bsse_lab, 431 held-out views | OpenLixel (default) | XGRIDS |
|---|---|---|
| Training time (one H200) / Gaussians | **8 min** / 1.8 M | 90 min / 3.69 M |
| LPIPS (perceptual, lower is better) | 0.285 | **0.223** |
| Sharpness (render detail ÷ photo detail) | 0.32 | **0.51** |
| SSIM / PSNR (registered) | **0.843** / **24.8 dB** | 0.832 / 23.4 dB |

XGRIDS' splat is visibly sharper: fine texture, labels, cables. Ours matches or beats it on
structure (SSIM) and PSNR, but is smoother. Reproduce with `tools/splat_compare.py`.

**What we tried** (25 variants, all scored on the same views):
* **Helped:** per-photo pose refinement (LPIPS 0.304 → 0.289), now the default.
* **Did not help:** 1.5–2× training resolution; native fisheye training; up to 3 M Gaussians;
  4× longer training; standard learning rates; no regularisation; MCMC densification.
* **Not the cause:** training on the scored views as well (LPIPS 0.285 → 0.284). So the gap
  isn't XGRIDS having seen those photos.

Sharpness is measured on the render alone, so ours genuinely holds less fine detail. Rolling
shutter and lens calibration are ruled out too: our blur doesn't grow with how fast the
scanner turns or toward the lens edge, and XGRIDS' splat shows exactly the same pattern, just
~2× sharper everywhere (`dev`-style diagnostic over 431 views). The gap is in the training
method itself.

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

**Several GPUs:** stages that run at the same time each get their own GPU. With 4 H200s, the
233 m lab scan runs every stage (camera refinement, mesh, panoramas, Gaussian splat, web
viewer, USD) in **17.4 min**, with the map finished after 8.9 min. The PBS job asks
for 4 GPUs by default. `jobs/submit_batch.sh` submits one job per scan, so a batch of scans
spreads over every free GPU on the cluster.

## Share and interoperate

<img src="docs/media/viewer.jpg" alt="OpenLixel web viewer showing the industrial hall point cloud with a height measurement">

<sub>The web viewer on the 395 m hall: 5.1 M of 27.7 M points streamed for this view, and a height measurement. Captured on a headless server with software rendering, hence the frame rate; a desktop GPU renders it in real time.</sub>

The `publish` stage (on by default; `openlixel publish WORKDIR` re-runs it on any finished run)
turns `output/` into shareable files:

| File | Format | Opens in |
|---|---|---|
| `output/web/` | static web viewer (three.js) | any browser: `openlixel serve WORKDIR`, or copy the folder to any web host |
| `output/web/data/tiles/tileset.json` | OGC **3D Tiles** 1.0 (`.pnts`, octree LOD, RGB + intensity + class) | CesiumJS, Cesium for Unreal / Unity, ArcGIS, 3DTilesRenderer |
| `…/tiles/tileset_ecef.json` | the same tiles placed on the globe *(georeferenced runs)* | Cesium ion, Google-Earth-style globes |
| `output/splat.spz` | **SPZ** Gaussian splat (Niantic's open format, ~12× smaller than PLY) | Spark and other SPZ viewers; LCC Studio imports PLY/SPZ |
| `output/splat.ply` | standard 3DGS PLY | every splat tool |
| `output/scene.usdc` | **OpenUSD**: map points + mesh + `ParticleField3DGaussianSplat` | Omniverse, Isaac Sim, usdview, Houdini; Blender (points/mesh) |
| `output/map.las` / `.e57` / `mesh.ply` | LAS 1.4, ASTM E57, PLY | CloudCompare, QGIS, Revit/Recap, MeshLab |

**Web viewer:** streams the full point cloud with level of detail. Colour by RGB, intensity,
height or class. Shows the Gaussian splat ([Spark](https://sparkjs.dev)), mesh and scan
path. Measures distance, height difference, area (surface and plan) and point coordinates
(in EPSG coordinates when georeferenced). A **clip box** cuts sections, and *Floor-plan
slice* shows a 1.0–1.6 m cut from above. **360° photos:** click a marker on the scan path to
step inside that panorama. The photo is aligned with the 3D data; arrow keys move to the
next one. *Copy link* saves the current view and layers in the URL.

**Served from the cluster** (`openlixel serve WORK [--edit]`), the viewer also talks to the
data:
* **Volume:** draw a polygon. The server measures fill and cut against the plane through
  its corners, on the full-resolution map, in under a second. Clip-box heights keep ceilings
  out indoors.
* **Edits** (`--edit`): use the clip box or a drawn polygon to *delete*, *keep only* or
  *re-classify* a region.
  *Save & apply on cluster* submits a GPU job that applies the edits to the full-resolution
  LAS, E57, splat and mesh, then re-publishes the viewer. That takes about 30 s for a 12 M
  point scan. Originals stay in `output/original/`, so edits can be changed or undone and
  re-applied. `openlixel edit WORK` applies `WORK/edits.json` from the command line.

A copy of `output/web` hosted anywhere else stays a read-only viewer. All libraries are
vendored, so the folder works offline and on intranets. Publishing the 395 m hall (27.7 M
points → 1,718 tiles, splat, mesh, USD) takes about 1.5 min on CPU.

<table><tr>
<td><img src="docs/media/viewer_splat.jpg" alt="Gaussian splat of the hall in the web viewer"></td>
<td><img src="docs/media/viewer_points.jpg" alt="Streamed point cloud of the hall in the web viewer"></td>
</tr><tr><td align="center"><sub>Gaussian splat (SPZ) in the browser</sub></td><td align="center"><sub>Point cloud (3D Tiles) from the same view</sub></td></tr>
<tr>
<td><img src="docs/media/viewer_pano.jpg" alt="Inside a 360 degree photo in the web viewer"></td>
<td><img src="docs/media/viewer_floorplan.jpg" alt="Floor-plan slice with the scan path, seen from above"></td>
</tr><tr><td align="center"><sub>Inside a 360° photo, stepping along the scan path</sub></td><td align="center"><sub>Clip box: 1.0–1.6 m floor-plan slice with the scan path</sub></td></tr>
<tr>
<td><img src="docs/media/viewer_area.jpg" alt="Area measurement of a floor patch"></td>
<td><img src="docs/media/viewer_edit.jpg" alt="Edit panel with delete and classify boxes"></td>
</tr><tr><td align="center"><sub>Area: surface 4.86 m², plan 4.84 m²</sub></td><td align="center"><sub>Edits (red: delete, blue: re-classify), applied on the cluster</sub></td></tr></table>

**Checks:**
* The SPZ writer was decoded by an independent SPZ implementation (Rust `spz` package).
  Every value is within one quantisation step.
* Rendered with gsplat from 24 matching viewpoints, the SPZ matches the PLY at
  **35.5 dB PSNR** (worst 33.3 dB). That is the format's normal quantisation loss, far below
  the splat's own error against the photos (~24 dB).
* The SPZ is converted to the format's y-up frame (positions, rotations, and the
  spherical-harmonic colours rotated band by band), so it opens upright in spec-following
  viewers.
* Every 3D Tiles `.pnts` tile is re-read and checked for its header, 8-byte alignment,
  point count and bounding box. The ECEF placement is exact to 0.02 mm across the scene.

*Why not LCC?* XGRIDS' LCC splat format is published only as a partial spec under a custom
licence (attribution, share-alike, a training-use restriction and PRC law). LCC Studio
imports PLY and SPZ, so OpenLixel writes those instead.

## Coverage of the XGRIDS software

| XGRIDS tool / feature | OpenLixel | Notes |
|---|---|---|
| **Lixel Studio**: SLAM, colour, denoise, LAS/E57 | ✅ | ~90 % of Studio's point-cloud quality on every measure ([table](#vs-lixel-studio)) |
| Lixel Studio: RTK / control-point georeferencing | ✅ | RTK only tested on synthetic data so far |
| Lixel Studio: panoramas, processing report | ✅ | `--extras`, `output/report.html` |
| **LCC Studio**: Gaussian splat training | ✅ | 15× faster, but less sharp ([comparison](#gaussian-splats)) |
| LCC Studio: LCC / LCC2 file format | ❌ | PLY, SPZ and OpenUSD instead (LCC's licence); LCC Studio imports PLY / SPZ |
| LCC Studio: splat level-of-detail | ✅ / ❌ | rendering LOD (Spark builds an LOD tree and renders within a splat budget); the SPZ is still downloaded in one piece, not paged |
| **LCC Scene / Model Editor**: crop, clean, classify | ✅ | box and polygon edits in the viewer, applied to every output on the cluster; no brush selection |
| Mesh / collision mesh | ✅ | coloured TSDF mesh (`--extras`), cropped by the same edits |
| **Sharing / publishing**: web viewer, measurement | ✅ | static viewer (any host), volume and edits when served from the cluster |

## Limitations and roadmap

* **Surface thickness:** raw maps now match Studio's (IMU-rate trajectory). After
  post-processing, Studio's walls are still thinner (4.6 vs 6.0 mm weighted), so the remaining
  gap is in denoising, not the trajectory.
* **Colour** is ~6 % behind Studio on held-out photos. Lens vignetting (measured: 88–90 % at
  80° off-axis, `--set colorize.vignetting=true`) and the trajectory rate each explain under 1 %. Edge-aware
  smoothing (`--set denoise.preset=sharp`) gets to 5.4 mm and a 3.9 mm floor, at a small cost
  in shape fidelity, so it is optional.
* **Georeferencing** is verified only on synthetic RTK fixes and synthetic control points;
  none of the test scans had GNSS.
* **Splat sharpness** trails XGRIDS (LPIPS 0.285 vs 0.223). Resolution, Gaussian count,
  training length, learning rates, rolling shutter and lens calibration are ruled out (see
  above); the remaining difference is in the training method.
* **Viewer:** the clip box cuts splats too, but edits aren't previewed on splats before they
  are applied. Not yet tried on phones or on scans much larger than 400 m.
* **Edits** are tested on local-coordinate runs. Georeferenced runs and E57 use the same code
  path, but it hasn't been exercised yet.
* **Ground classification** depends on the lidar seeing the floor (weak in small rooms).
* **Not implemented:** the native LCC format (see above).
* **Large web meshes** are decimated to 1.2 M triangles for the browser
  (`publish.web_mesh_faces`); USD and `mesh.ply` keep the full mesh.

## Usage

```bash
env/bin/python -m openlixel run scan.xbin -o work --only colorize+export       # re-run part of it
env/bin/python -m openlixel run scan.xbin -o work --set export.format=laz       # any setting
env/bin/python -m openlixel run scan.xbin -o work --set denoise.preset=strong   # or =off
env/bin/python -m openlixel run scan.xbin -o work --set images.anonymize=true   # blur people in outputs
env/bin/python -m openlixel run scan.xbin -o work --set slam.engine=onboard     # use the K1's own trajectory
env/bin/python -m openlixel run scan.xbin -o work --device cpu                  # no GPU
env/bin/python -m openlixel fuse work_a work_b -o fused                         # merge overlapping scans (then: publish fused)
env/bin/python -m openlixel run scan.xbin -o work --set export.e57=true        # also write map.e57
env/bin/python -m openlixel info scan.xbin                                      # what is inside a scan
env/bin/python -m openlixel report work                                         # (re)write work/output/report.html
env/bin/python -m openlixel publish work                                        # (re)build web viewer, 3D Tiles, SPZ, USD
env/bin/python -m openlixel serve work --host 0.0.0.0                           # share the viewer on your network
env/bin/python -m openlixel serve work --edit                                   # + volume and edits applied by GPU jobs
env/bin/python -m openlixel edit work                                           # apply work/edits.json, re-publish
env/bin/python -m openlixel spz splat.ply                                       # convert any 3DGS .ply to .spz
env/bin/python -m openlixel georef work --points gcp.csv --epsg 32643           # georeference from control points
jobs/submit_batch.sh /data/work a/scan.xbin b/scan.xbin -- --extras --splat     # many scans at once (PBS)
env/bin/python -m pytest tests -q                                               # format / georef tests
```

All settings and defaults live in [`openlixel/config.py`](openlixel/config.py); override with
`--config my.yaml` (deep-merged) or `--set section.key=value`. `qsub -v` splits values on
commas, so separate stage lists with `+` inside `ARGS`.

**Outputs** (`WORKDIR/output/`): `map.las` (LAS 1.4 point format 7 with RGB, intensity, GPS
time and classification), `map_1cm.las`, optional `map.e57`, `trajectory.txt` (TUM format, IMU
frame), `summary.json`, **`report.html`** (a self-contained processing report: scan and device,
per-stage results, accuracy indicators, timings, trajectory and preview images), and with
`--extras` / `--splat` also `mesh.ply`, `panoramas/`, `splat.ply` and `splat.spz`. The `publish`
stage adds `web/` (viewer + 3D Tiles), `scene.usdc` and `splat.spz` ([details](#share-and-interoperate)).
LAS classes: 1 unclassified, 2 ground (noise is dropped by default).

**Georeferencing**: if the scan folder has the K1's `project_data/gnss.csv`, RTK-fixed records
are matched to the antenna position on the trajectory (lever arm from `extrinsic_rtk.yaml`)
and the map is written in UTM (zone chosen automatically, or `georef.crs_epsg`) with the CRS
embedded. The fit includes the projection's scale at the site (UTM grid metres differ from
ground metres by up to ~1000 ppm). Verified on synthetic fixes from a real 395 m trajectory
(1.5 cm noise, 5 % multipath outliers): heading error 0.004°, worst position error 0.7 cm.
Not yet tried on real RTK data.

**Without RTK**, use surveyed control points: `openlixel georef WORK --points gcp.csv --epsg N`.
The CSV columns are `name,x,y,z,E,N,H`, with `x,y,z` read off the web viewer's Point tool. The
command reports per-point residuals and re-georeferences the finished outputs in place. With
1 cm survey noise on 5 points of a lab scan, the map landed within 3.7 mm (median) of the
truth.

## Evaluation tools

| Tool | Purpose |
|---|---|
| `tools/compare_maps.py WORK REF.las` | nearest-neighbour agreement with another map |
| `tools/compare_traj.py REF EST…` | ATE and drift between trajectories (ours, on-board, Lixel Studio) |
| `tools/crispness.py WORK name=traj\|cloud…` | wall thickness: a quality score that needs no ground truth |
| `tools/render_compare.py WORK [--ref REF.las]` | renders coloured maps from real camera poses and scores them against photos |
| `tools/splat_compare.py WORK [--splat …] [--ref …]` | scores splats (ours or another program's SPZ) on the same held-out photos: PSNR / SSIM / LPIPS, registered, plus sharpness |
| `tools/preview.py MAP.las OUT` | top-down and side quick-look images |
| `tools/make_media.py` | regenerates the figures in this README |

## Setup details

* Python 3.12 venv in `env/` with torch (CUDA 12.6), numba, laspy, rosbags, ultralytics,
  dufomap, pypatchworkpp, scikit-image, pyproj, gsplat, usd-core, lpips
  ([`setup/requirements.txt`](setup/requirements.txt)). Web-viewer libraries are vendored in
  `openlixel/web/vendor/` (refresh with `setup/vendor_web.sh`).
* Tests: `env/bin/python -m pytest tests -q`. They also run on GitHub Actions on every push.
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
[PyTorch](https://pytorch.org). The web viewer vendors [three.js](https://threejs.org) (MIT),
[Spark](https://sparkjs.dev) (MIT) and [3DTilesRenderer](https://github.com/NASA-AMMOS/3DTilesRendererJS)
(Apache-2.0); USD export uses [OpenUSD](https://openusd.org) (`usd-core`, modified Apache 2.0 licence); the SPZ
writer follows Niantic's [SPZ format](https://github.com/nianticlabs/spz) (MIT); splat evaluation uses
[LPIPS](https://github.com/richzhang/PerceptualSimilarity) (BSD-2) and web meshes are simplified with
[fast-simplification](https://github.com/pyvista/fast-simplification) (MIT). The people/vehicle segmentation stage is optional
(`--set images.segment=false`) if the AGPL licence of Ultralytics is a concern.

*Lixel, Lixel Kity K1 and Lixel Studio are products of XGRIDS. OpenLixel is an independent
project and is not affiliated with or endorsed by XGRIDS.*

## License

OpenLixel is released under the [Apache License 2.0](LICENSE). It calls third-party tools
under their own licences (listed under Credits); the optional people/vehicle segmentation
uses Ultralytics YOLO, which is AGPL-3.0 — disable it with `--set images.segment=false` if
that matters for your use.

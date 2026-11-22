"""Default configuration. Override with --config my.yaml (deep-merged) or --set a.b=value."""
import copy

import yaml

# Stage order. "core" stages run by default; "extra" stages run when enabled or requested.
STAGES = [
    "ingest",      # 1  DATAPARSE      .xbin -> lidar/IMU/images/calibration
    "images",      # 2  IMAGE_PARSE    camera masks + person segmentation (+ anonymize)
    "slam",        # 3-5 LIO + GLOBALOPT  GLIM (GPU VGICP odometry, loop closure, global BA)
    "mapbuild",    # map assembly      per-point de-skew with the optimised trajectory (GPU)
    "dynamic",     # 7  DYNAMICREMOVE  DUFOMap ray-casting
    "filter",      # 8  FILTER         GPU density outlier removal + ground (progressive morphology)
    "denoise",     # surface noise    edge-preserving GPU projection onto local planes
    "sfm",         # 10 SFM            COLMAP camera pose refinement against the lidar map
    "colorize",    # 11 COLOR          GPU projection, occlusion, exposure balancing
    "upsample",    # 9  UPSAMPLE       surface-aware densification (optional)
    "georef",      # 4  GNSS-LIO      RTK fixes -> real-world coordinates (skipped without GNSS)
    "export",      # LAS/LAZ output
    "mesh",        # extra: TSDF mesh
    "pano",        # extra: 360 panoramas
    "splat",       # extra: 3D Gaussian Splatting (gsplat), lidar-initialised
    "publish",     # web viewer (3D Tiles + SPZ), SPZ, OpenUSD scene - from output/ only
]

DEFAULTS = {
    "device": "auto",
    "parallel": 3,                  # stages running at once (they share CPU and GPU); 1 = sequential
    "stages": {"ingest": True, "images": True, "slam": True, "mapbuild": True, "dynamic": True,
               "filter": True, "denoise": True, "sfm": False, "colorize": True, "upsample": False, "georef": True, "export": True,
               "mesh": False, "pano": False, "splat": False, "publish": True},
    "ingest": {"images": True, "jpeg_quality": 95, "verify_crc": False},
    "images": {
        "auto_mask": True,          # mask scanner body / lens vignette from image statistics
        "mask_dir": "",             # or use fixed masks camera_<i>.png from this folder
        "max_theta_deg": 80.0,      # usable fisheye field of view (half-angle)
        "segment": True,            # person/vehicle segmentation (YOLO-seg) -> excluded from colour
        "seg_model": "yolo11x-seg.pt",
        "seg_classes": [0, 1, 2, 3, 5, 7],   # person, bicycle, car, motorcycle, bus, truck
        "seg_conf": 0.25,
        "anonymize": False,         # blur people (+ plates if plate_model) in the output images
        "plate_model": "",
        "blur_kernel": 51,
    },
    "slam": {
        "engine": "glim",           # glim | onboard (use the scanner's own trajectory)
        "container": "",            # default: <project>/containers/glim_sb (sandbox) or glim.sif
        "gpu": True,                # GLIM GPU (VGICP_GPU) modules; False -> CPU modules
        "min_range": 0.5,
        "max_range": 100.0,
        "downsample": 0.15,         # GLIM preprocessing voxel (m); 0.15 was closer to Lixel Studio than 0.25
        "random_downsample_target": 10000,
        "voxel_resolution": 0.15,
        "loop_max_distance": 100.0, # implicit loop closure search radius (m)
        "loop_min_overlap": 0.2,
        "threads": 16,
        "imu_acc_noise": 0.05,
        "imu_gyro_noise": 0.02,
        "keep_bag": False,
        "ba": True,                 # joint lidar bundle adjustment after GLIM (openlixel/lidar_ba.py)
        "ba_params": {},
    },
    "mapbuild": {"min_range": 0.5, "max_range": 120.0, "every": 1, "voxel": 0.0,
                 # imu: the optimised trajectory refined to the IMU rate (~200 Hz) by gyro integration
                 # (openlixel/imu_densify.py); raw-map walls 12.9 -> 10.4 mm, the same as Studio's 200 Hz
                 # trajectory. slam: 10 Hz optimised poses only. onboard: the K1's own trajectory.
                 "trajectory": "imu"},
    "dynamic": {"resolution": 0.1, "d_s": 0.2, "d_p": 2, "every": 1, "max_range": 60.0,
                "threads": 0},                       # 0 = all available cores
    "filter": {
        "outlier": True, "voxel": 0.05, "min_neighbors": 6,   # 3x3x3-voxel density test (GPU)
        "sor": True, "sor_k": 16, "sor_std": 2.5,             # statistical outlier removal (GPU kNN)
        "ground": True, "ground_method": "dtm",               # dtm (map-level) | patchwork (per scan)
        "ground_tol": 0.10,
        "drop_noise": True,
    },
    # 15 cm planar patches: walls ~3x thinner, edges/corners move ~1 mm. preset "sharp" = edge-aware
    # (bilateral) smoothing: thinner walls / flatter floors, slightly less shape-faithful; "strong" = 25 cm
    # patches (rounds small shapes); "off" = selection only.
    "denoise": {"select": True, "select_voxel": 0.10, "select_ratio": 1.25, "select_slack": 0.5,
                "preset": "normal", "k": 64, "cell": 0.15, "support_voxel": 0.02, "sigma": 0.08,
                "sv_full": 0.04, "sv_none": 0.10, "max_move": 0.03, "iters": 2},
    "sfm": {"every": 4, "matcher": "sequential", "sift_features": 4096, "overlap": 6, "ransac_trials": 1000, "pinhole_width": 1600, "pinhole_fov_deg": 110, "max_correction_m": 0.10,
            "max_correction_deg": 2.0, "container": ""},
    "colorize": {"window": 1.5, "max_dist": 40.0, "max_theta_deg": 85.0, "exposure_balance": True,
                 "blend_margin": 1.0, "blend_tau": 0.4, "gain_stride": 3,
                 "depth_buffer_scale": 8, "occlusion_tol": 0.03, "batch_images": 8},
    "upsample": {"voxel": 0.02, "radius": 0.06, "min_planarity": 0.6, "max_new_ratio": 1.0},
    "georef": {"status": [4], "min_fixes": 10, "max_sigma": 0.10, "min_span_m": 5.0, "max_rms_m": 0.20,
               "vertical": "msl", "crs_epsg": 0, "gnss_csv": ""},   # status 4 = RTK fixed (GGA quality)
    "export": {"e57": False,                     # also write map.e57 (ASTM E57, via libE57Format)
               "format": "las", "voxel": 0.0, "also_voxel": 0.01, "drop_classes": [7],
               "crs_epsg": 0, "name": "map"},
    "mesh": {"voxel": 0.05, "sdf_trunc": 0.15, "every": 2, "min_weight": 3.0, "color": True},
    "splat": {"every": 2, "width": 1200, "fov_deg": 100.0, "view_yaws_deg": [-40.0, 40.0], "max_theta_deg": 85.0,
              "holdout": 10, "init_voxel": 0.02, "cap_max": 3_000_000, "iters": 30_000, "sh_degree": 3,
              "affine_lr": 1e-3, "opacity_reg": 0.01, "scale_reg": 0.01,
              # standard 3DGS densification beat MCMC on lidar-initialised scenes: MCMC relocation pulls
              # Gaussians off the lidar surfaces (held-out PSNR fell over training); means lr 0.3x (of 25
              # variants scored on shared views, 0.3x + pose refinement was best overall; 1x is softer)
              "strategy": "default", "means_lr_scale": 0.3, "init_opacity": 0.1,
              # per-photo pose refinement (~0.1 deg / 7 mm per photo): LPIPS 0.304 -> 0.289, SSIM 0.833 -> 0.840
              # on held-out views, +1.4 min. camera=fisheye (native fisheye photos) did not beat it on shared views.
              "pose_opt": True, "camera": "pinhole"},
    "pano": {"every": 10, "width": 4096, "max_theta_deg": 88.0, "feather_deg": 6.0},
    "publish": {"title": "", "tiles": True, "tiles_max_points": 50_000, "tiles_res": 128,
                "spz": True, "web_mesh": True, "web_mesh_faces": 1_200_000, "trajectory_points": 5000,
                "usd": True, "usd_points": True, "usd_points_voxel": 0.01, "usd_mesh": True, "usd_splat": True},
}


def deep_merge(a, b):
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def parse_set(cfg, items):
    for it in items or []:
        key, val = it.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(val)
    return cfg


def load_config(path=None, sets=None):
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        cfg = deep_merge(cfg, yaml.safe_load(open(path)))
    return parse_set(cfg, sets)

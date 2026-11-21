"""Stage 10 - SFM: refine camera poses against image evidence with COLMAP (GPU SIFT).

Initial camera poses come from the lidar trajectory + calibration. COLMAP triangulates
feature tracks with those poses fixed, then bundle adjustment refines the poses only
(intrinsics fixed to the factory kb4 calibration). The refined set is re-anchored to the
lidar frame (BA has a free gauge) and only small, plausible corrections are accepted:
they absorb residual time-sync / extrinsic error so colour lands on the right geometry.
Output: camera_poses.npz {keys: "camera/file.jpg", T_world_cam: [N,4,4]}.
"""
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..util import log, mat_to_quat, write_json

NAME = "sfm"
PINHOLE = 1


def pinhole_maps(c, width, fov_deg):
    """Remap tables from a virtual pinhole camera (same orientation as the fisheye) into
    the fisheye image. COLMAP 4.3-dev rejects every pair under OPENCV_FISHEYE during
    two-view verification, while rectified pinhole images verify normally."""
    from ..calib import kb4_project
    W = int(width)
    H = int(round(W * 3 / 4))
    f = (W / 2) / np.tan(np.radians(fov_deg) / 2)
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    rays = np.stack([(u - (W - 1) / 2) / f, (v - (H - 1) / 2) / f, np.ones_like(u)], -1).reshape(-1, 3)
    mx, my, _ = kb4_project(c["K"], c["D"], rays)
    return (mx.reshape(H, W).astype(np.float32), my.reshape(H, W).astype(np.float32),
            [f, f, W / 2, H / 2], W, H)          # COLMAP params: pixel centres at +0.5


def _prep_image(args):
    import cv2
    src, dst, mdst, maps, static_mask, seg_path = args
    mx, my = maps
    im = cv2.remap(cv2.imread(src), mx, my, cv2.INTER_LINEAR,
                   borderMode=cv2.BORDER_CONSTANT)
    cv2.imwrite(dst, im, [cv2.IMWRITE_JPEG_QUALITY, 95])
    m = static_mask.astype(np.uint8) * 255
    if seg_path:
        s = cv2.imread(seg_path, cv2.IMREAD_GRAYSCALE)
        m = m.copy()
        m[cv2.resize(s, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_NEAREST) > 127] = 0
    cv2.imwrite(mdst, cv2.remap(m, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT))


def run(ctx):
    from .. import containers
    from .colorize import load_masks, seg_mask_path, image_source
    from .mapbuild import trajectory_for
    cfg = ctx.cfg["sfm"]
    d = ctx.stage_dir(NAME)
    scan = ctx.scan()
    traj = trajectory_for(ctx)
    cams = {c["name"]: c for c in scan.cal.cameras}
    imgs = scan.images()
    masks = load_masks(ctx, scan.cal.cameras)
    ws = os.path.join(d, "colmap")
    for sub in ("images", "masks", "known", "tri", "ba", "txt"):
        os.makedirs(os.path.join(ws, sub), exist_ok=True)

    jobs, entries, pin = [], [], {}
    for cam, (ts, fs) in imgs.items():
        if cam not in cams:
            continue
        c = cams[cam]
        mx, my, params, W, H = pinhole_maps(c, cfg.get("pinhole_width", 1600), cfg.get("pinhole_fov_deg", 110))
        pin[cam] = (params, W, H)
        os.makedirs(os.path.join(ws, "images", cam), exist_ok=True)
        os.makedirs(os.path.join(ws, "masks", cam), exist_ok=True)
        for t, f in list(zip(ts, fs))[::cfg["every"]]:
            if not traj.t[0] <= t <= traj.t[-1]:
                continue
            name = f"{cam}/{os.path.basename(f)}"
            jobs.append((image_source(ctx, cam, f), os.path.join(ws, "images", name),
                         os.path.join(ws, "masks", name + ".png"), (mx, my), masks[cam], seg_mask_path(ctx, cam, f)))
            T_wc = traj.T_at(t) @ c["T_imu_cam"]
            entries.append((name, cam, t, T_wc, 1.0))
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(_prep_image, jobs))
    log(f"{len(entries)} images prepared for SfM")

    db = os.path.join(ws, "database.db")
    if os.path.exists(db):
        os.remove(db)
    cont = containers.find_image("colmap", cfg.get("container", ""))
    logf = os.path.join(d, "colmap.log")
    gpu = ctx.device.type == "cuda"
    G = "1" if gpu else "0"
    run = lambda cmd: containers.run(cont, cmd, {ws: "/ws"}, logf, gpu=gpu)
    run(f"colmap feature_extractor --database_path /ws/database.db --image_path /ws/images "
        f"--ImageReader.mask_path /ws/masks --ImageReader.camera_model PINHOLE "
        f"--ImageReader.single_camera_per_folder 1 --FeatureExtraction.use_gpu {G} "
        f"--SiftExtraction.max_num_features {cfg.get('sift_features', 4096)}")

    # fix the intrinsics to the virtual pinhole cameras
    con = sqlite3.connect(db)
    cam_ids = {}
    for image_id, name, camera_id in con.execute("SELECT image_id, name, camera_id FROM images"):
        cam_ids[name] = (image_id, camera_id)
    per_cam = {}
    for name, cam, t, T_wc, _ in entries:
        if name in cam_ids:
            per_cam[cam_ids[name][1]] = pin[cam]
    for camera_id, (params, W, H) in per_cam.items():
        con.execute("UPDATE cameras SET model=?, width=?, height=?, params=? WHERE camera_id=?",
                    (PINHOLE, W, H, np.array(params, np.float64).tobytes(), camera_id))
    con.commit()
    con.close()

    # poses are known from the lidar, so short-baseline neighbours are enough to triangulate
    run(f"colmap sequential_matcher --database_path /ws/database.db "
        f"--SequentialMatching.overlap {cfg.get('overlap', 6)} --SequentialMatching.quadratic_overlap 0 "
        f"--TwoViewGeometry.max_num_trials {cfg.get('ransac_trials', 1000)} --TwoViewGeometry.min_inlier_ratio 0.25 "
        f"--FeatureMatching.use_gpu {G}")

    # known-pose model
    with open(os.path.join(ws, "known", "cameras.txt"), "w") as f:
        for camera_id, (params, W, H) in per_cam.items():
            f.write(f"{camera_id} PINHOLE {W} {H} " + " ".join(f"{v:.10g}" for v in params) + "\n")
    with open(os.path.join(ws, "known", "images.txt"), "w") as f:
        for name, cam, t, T_wc, s in entries:
            if name not in cam_ids:
                continue
            T_cw = np.linalg.inv(T_wc)
            qx, qy, qz, qw = mat_to_quat(T_cw[:3, :3])
            tx, ty, tz = T_cw[:3, 3]
            iid, cid = cam_ids[name]
            f.write(f"{iid} {qw:.12g} {qx:.12g} {qy:.12g} {qz:.12g} {tx:.12g} {ty:.12g} {tz:.12g} {cid} {name}\n\n")
    open(os.path.join(ws, "known", "points3D.txt"), "w").close()

    run("colmap point_triangulator --database_path /ws/database.db --image_path /ws/images "
        "--input_path /ws/known --output_path /ws/tri --refine_intrinsics 0")
    run("colmap model_converter --input_path /ws/tri --output_path /ws/txt --output_type TXT")
    pts3d = read_points3d(os.path.join(ws, "txt", "points3D.txt"))
    log(f"triangulated {len(pts3d):,} points with the lidar camera poses held fixed")
    if len(pts3d) < 500:
        raise RuntimeError(f"SfM triangulated only {len(pts3d)} points - refinement not trustworthy")
    obs = read_image_obs(os.path.join(ws, "txt", "images.txt"))
    params_by_cid = {cid: pr for cid, (pr, _, _) in per_cam.items()}

    # pose-only refinement: 3D points fixed (they live in the lidar frame, so no gauge or
    # scale drift); each camera pose is refined by robust PnP and kept only if it lowers
    # that image's reprojection error and stays a small correction.
    init = {n: T for n, _, _, T, _ in entries}
    keys, poses, dts, drs, e0s, e1s = [], [], [], [], [], []
    accepted = 0
    for n in sorted(init):
        T0 = init[n]
        T = T0
        if n in obs:
            cid, uv, pid = obs[n]
            k = np.array([i in pts3d for i in pid])
            if k.sum() >= cfg.get("min_points", 40):
                X = np.array([pts3d[i] for i in pid[k]])
                r = refine_pose(T0, X, uv[k], params_by_cid[cid])
                if r is not None:
                    T1, e0, e1 = r
                    dT = np.linalg.inv(T0) @ T1
                    dt = float(np.linalg.norm(dT[:3, 3]))
                    dr = float(np.degrees(np.arccos(np.clip((np.trace(dT[:3, :3]) - 1) / 2, -1, 1))))
                    dts.append(dt); drs.append(dr); e0s.append(e0); e1s.append(e1)
                    if dt <= cfg["max_correction_m"] and dr <= cfg["max_correction_deg"] and e1 < e0:
                        T = T1
                        accepted += 1
        keys.append(n)
        poses.append(T)
    np.savez(os.path.join(d, "camera_poses.npz"), keys=np.array(keys), T_world_cam=np.array(poses))
    med = lambda v: float(np.median(v)) if v else None
    rep = {"images": len(entries), "triangulated_points": len(pts3d), "refined": len(dts), "accepted": accepted,
           "median_correction_m": med(dts), "median_correction_deg": med(drs),
           "median_reproj_px_before": med(e0s), "median_reproj_px_after": med(e1s)}
    write_json(os.path.join(d, "report.json"), rep)
    log(f"SfM: {accepted}/{len(dts)} pose corrections accepted (median {rep['median_correction_m'] * 100:.1f} cm, "
        f"{rep['median_correction_deg']:.2f} deg); reprojection {rep['median_reproj_px_before']:.2f} -> "
        f"{rep['median_reproj_px_after']:.2f} px")


def read_points3d(path):
    out = {}
    for l in open(path):
        if l.startswith("#") or not l.strip():
            continue
        p = l.split()
        out[int(p[0])] = np.array([float(p[1]), float(p[2]), float(p[3])])
    return out


def read_image_obs(path):
    """images.txt -> {name: (camera_id, uv [N,2], point3d_id [N])} for observed points."""
    out = {}
    lines = [l.rstrip("\n") for l in open(path) if not l.startswith("#")]
    i = 0
    while i < len(lines):
        p = lines[i].split()
        if len(p) == 10 and p[9].lower().endswith((".jpg", ".png")):
            pts = lines[i + 1].split() if i + 1 < len(lines) else []
            a = np.array(pts, np.float64).reshape(-1, 3) if pts else np.zeros((0, 3))
            a = a[a[:, 2] >= 0]
            out[p[9]] = (int(p[8]), a[:, :2], a[:, 2].astype(np.int64))
            i += 2
        else:
            i += 1
    return out


def refine_pose(T_wc, X, uv, params, max_px=4.0):
    """Robust PnP refinement of one pinhole camera. -> (T_wc_new, err_before, err_after)."""
    import cv2
    f, fy, cx, cy = params
    K = np.array([[f, 0, cx - 0.5], [0, fy, cy - 0.5], [0, 0, 1]])      # COLMAP -> OpenCV centres
    T_cw = np.linalg.inv(T_wc)
    rvec, _ = cv2.Rodrigues(T_cw[:3, :3])
    tvec = T_cw[:3, 3].reshape(3, 1)

    def err(rv, tv, sel):
        pr, _ = cv2.projectPoints(X[sel], rv, tv, K, None)
        return np.linalg.norm(pr.reshape(-1, 2) - uv[sel], axis=1)

    allk = np.ones(len(X), bool)
    e = err(rvec, tvec, allk)
    inl = e < max_px
    if inl.sum() < 30:
        return None
    e0 = float(np.median(e[inl]))
    rv, tv = cv2.solvePnPRefineLM(X[inl], uv[inl], K, None, rvec.copy(), tvec.copy())
    inl2 = err(rv, tv, allk) < max_px
    if inl2.sum() >= 30:
        rv, tv = cv2.solvePnPRefineLM(X[inl2], uv[inl2], K, None, rv, tv)
    e1 = float(np.median(err(rv, tv, inl)))                         # same point set as e0
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(rv)[0]
    T[:3, 3] = tv.ravel()
    return np.linalg.inv(T), e0, e1


class PoseCorrector:
    """Camera poses for every image: SfM-refined where available, otherwise the trajectory pose
    with the SfM correction interpolated in time from the neighbouring refined images of the same
    camera (translation linearly, rotation by slerp, within `max_gap` s). Corrections drift slowly
    (time sync, extrinsic), so this extends SfM's benefit to the frames it did not process."""

    def __init__(self, ctx, traj, cams, max_gap=2.0):
        from scipy.spatial.transform import Rotation
        self.traj, self.cams, self.max_gap = traj, cams, max_gap
        self.refined, self.per_cam = {}, {}
        p = os.path.join(ctx.stage_dir("sfm", create=False), "camera_poses.npz")
        if not (ctx.has("sfm") and os.path.exists(p)):
            return
        z = np.load(p, allow_pickle=True)
        self.refined = dict(zip(z["keys"], z["T_world_cam"]))
        rows = {}
        for key, T in self.refined.items():
            cam, fn = key.split("/", 1)
            if cam not in cams:
                continue
            t = float(fn[:-4])
            D = T @ np.linalg.inv(self.T_init(cam, t))          # world-frame correction
            rows.setdefault(cam, []).append((t, Rotation.from_matrix(D[:3, :3]).as_rotvec(), D[:3, 3]))
        for cam, r in rows.items():
            r.sort(key=lambda x: x[0])
            self.per_cam[cam] = (np.array([x[0] for x in r]), Rotation.from_rotvec(np.array([x[1] for x in r])),
                                 np.array([x[2] for x in r]))

    def T_init(self, cam, t):
        return self.traj.T_at(t) @ self.cams[cam]["T_imu_cam"]

    def T_world_cam(self, cam, t, key=None):
        if key is not None and key in self.refined:
            return self.refined[key]
        T0 = self.T_init(cam, t)
        if cam not in self.per_cam:
            return T0
        ts, rots, tr = self.per_cam[cam]
        j = int(np.searchsorted(ts, t))
        if j == 0 or j == len(ts) or ts[j] - ts[j - 1] > self.max_gap:
            return T0
        from scipy.spatial.transform import Slerp
        a = (t - ts[j - 1]) / (ts[j] - ts[j - 1])
        R = Slerp([0.0, 1.0], rots[[j - 1, j]])([a]).as_matrix()[0]
        D = np.eye(4)
        D[:3, :3] = R
        D[:3, 3] = (1 - a) * tr[j - 1] + a * tr[j]
        return D @ T0

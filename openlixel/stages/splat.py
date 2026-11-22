"""Extra - SPLAT: 3D Gaussian Splatting with gsplat (Apache-2.0), lidar-initialised.

Training views are perspective crops rectified on the GPU from the fisheye frames (two
views per frame, turned left/right); lens-rim and people/vehicle masks are rectified with
them and excluded from the loss. Camera poses come from SfM (where refined) or the SLAM
trajectory + calibration. Gaussians start from the coloured lidar map (voxel-thinned),
which gives far better geometry than the sparse SfM points 3DGS usually starts from.
Densification uses gsplat's MCMC strategy with a hard cap; a per-image colour affine
absorbs the cameras' auto-exposure. Every `holdout`-th view is held out for PSNR/SSIM.
Output: output/splat.ply (standard 3DGS PLY, opens in SuperSplat and other viewers).
"""
import math
import os
import time

import numpy as np

from ..calib import kb4_project
from ..util import load_cloud, log, write_json

NAME = "splat"
C0 = 0.28209479177387814                       # SH degree-0 constant


def view_rotations(yaws_deg):
    out = []
    for y in yaws_deg:
        a = math.radians(y)
        out.append(np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]))
    return out


def ssim(x, y, C1=0.01 ** 2, C2=0.03 ** 2):
    """x, y: [1,3,H,W] in 0..1. 11x11 Gaussian SSIM."""
    import torch
    import torch.nn.functional as F
    g = torch.exp(-((torch.arange(11, device=x.device) - 5) ** 2) / (2 * 1.5 ** 2))
    g = (g / g.sum()).view(1, 1, 1, -1)
    w = (g.transpose(2, 3) @ g).expand(3, 1, 11, 11)
    mu1, mu2 = F.conv2d(x, w, padding=5, groups=3), F.conv2d(y, w, padding=5, groups=3)
    s1 = F.conv2d(x * x, w, padding=5, groups=3) - mu1 ** 2
    s2 = F.conv2d(y * y, w, padding=5, groups=3) - mu2 ** 2
    s12 = F.conv2d(x * y, w, padding=5, groups=3) - mu1 * mu2
    m = ((2 * mu1 * mu2 + C1) * (2 * s12 + C2)) / ((mu1 ** 2 + mu2 ** 2 + C1) * (s1 + s2 + C2))
    return m


class Views:
    """Rectified training views kept in host memory (uint8), uploaded per step."""

    def __init__(self, ctx, cfg, traj, dev):
        import cv2
        import torch
        import torch.nn.functional as F
        from .colorize import _decode, image_source, load_masks, seg_mask_path
        scan = ctx.scan()
        cams = {c["name"]: c for c in scan.cal.cameras}
        masks = load_masks(ctx, scan.cal.cameras)
        from .sfm import PoseCorrector
        poses = PoseCorrector(ctx, traj, cams)
        W, H, fov = cfg["width"], int(round(cfg["width"] * 3 / 4)), cfg["fov_deg"]
        f = (W / 2) / math.tan(math.radians(fov) / 2)
        self.K = torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]], dtype=torch.float32)
        self.W, self.H = W, H
        u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
        rays0 = np.stack([(u - W / 2) / f, (v - H / 2) / f, np.ones_like(u)], -1).reshape(-1, 3)
        rots = view_rotations(cfg["view_yaws_deg"])
        grids = {}
        for cname, c in cams.items():
            for vi, Rv in enumerate(rots):
                rc = rays0 @ Rv.T                                  # view ray -> camera frame
                mx, my, th = kb4_project(c["K"], c["D"], rc)
                g = np.stack([mx / (c["width"] - 1) * 2 - 1, my / (c["height"] - 1) * 2 - 1], -1)
                ok = (th < np.radians(cfg["max_theta_deg"])).reshape(H, W)
                grids[(cname, vi)] = (torch.as_tensor(g.reshape(1, H, W, 2), dtype=torch.float32, device=dev),
                                      torch.as_tensor(ok, device=dev))
        imgs = scan.images()
        self.rgb, self.mask, self.T_cw, self.keys = [], [], [], []
        n_frames = 0
        for cname, (ts, fs) in imgs.items():
            if cname not in cams:
                continue
            c = cams[cname]
            mfull = torch.as_tensor(masks[cname], device=dev).float()[None, None]
            for t, fpath in list(zip(ts, fs))[::cfg["every"]]:
                if not traj.t[0] <= t <= traj.t[-1]:
                    continue
                key = f"{cname}/{os.path.basename(fpath)}"
                T_wc = poses.T_world_cam(cname, t, key)
                img = _decode(image_source(ctx, cname, fpath), dev).float()[None] / 255.0
                m = mfull.clone()
                sp = seg_mask_path(ctx, cname, fpath)
                if sp is not None:
                    seg = cv2.imread(sp, cv2.IMREAD_GRAYSCALE) > 127
                    seg = torch.as_tensor(cv2.resize(seg.astype(np.uint8), (c["width"], c["height"]),
                                                     interpolation=cv2.INTER_NEAREST), device=dev).float()
                    m = m * (1 - seg)[None, None]
                for vi, Rv in enumerate(rots):
                    g, ok = grids[(cname, vi)]
                    r = F.grid_sample(img, g, mode="bilinear", align_corners=True)[0]
                    mm = (F.grid_sample(m, g, mode="nearest", align_corners=True)[0, 0] > 0.5) & ok
                    if mm.float().mean() < 0.3:
                        continue
                    Tv = np.eye(4)
                    Tv[:3, :3] = Rv
                    T_cv = T_wc @ Tv                                    # view -> world
                    self.rgb.append((r.permute(1, 2, 0) * 255).byte().cpu())
                    self.mask.append(mm.cpu())
                    self.T_cw.append(np.linalg.inv(T_cv).astype(np.float32))
                    self.keys.append(f"{key}#{vi}")
                n_frames += 1
        self.T_cw = np.stack(self.T_cw)
        log(f"  {len(self.rgb)} training views from {n_frames} fisheye frames ({W}x{H}, {fov} deg)")

    def __len__(self):
        return len(self.rgb)

    packed = True

    def cam_args(self, i, dev):
        return {"Ks": self.K.to(dev)[None]}

    def get(self, i, dev):
        import torch
        return (self.rgb[i].to(dev, non_blocking=True).float() / 255.0, self.mask[i].to(dev, non_blocking=True),
                torch.as_tensor(self.T_cw[i], device=dev))


class FisheyeViews:
    """The fisheye photos at (area-downscaled) native resolution and full field of view.

    fisheye_mode "equidistant" (default): each photo is remapped once to an exact equidistant
    fisheye (r = f * theta) with the same focal length - a near-identity warp, as the K1's
    Kannala-Brandt terms are small - and rendered with gsplat's differentiable fisheye camera,
    so standard densification works. "ut": the original Kannala-Brandt photos rendered through
    3DGUT (no 2D gradients: needs strategy=mcmc)."""

    def __init__(self, ctx, cfg, traj, dev):
        import cv2
        import torch
        import torch.nn.functional as F
        from .colorize import _decode, image_source, load_masks, seg_mask_path
        from .sfm import PoseCorrector
        scan = ctx.scan()
        cams = {c["name"]: c for c in scan.cal.cameras}
        masks = load_masks(ctx, scan.cal.cameras)
        poses = PoseCorrector(ctx, traj, cams)
        sc = float(cfg.get("fisheye_scale", 0.5))
        self.eval3d = bool(cfg.get("fisheye_eval3d", False))
        self.mode = cfg.get("fisheye_mode", "equidistant")
        self.packed = self.mode != "ut"
        self.cam_names, self.Ks, self.Ds = [], [], []
        lim = {}
        for cname, c in cams.items():
            fx, fy, cx, cy = c["K"]
            K = np.array([[fx * sc, 0, (cx + 0.5) * sc], [0, fy * sc, (cy + 0.5) * sc], [0, 0, 1]], np.float32)
            self.cam_names.append(cname); self.Ks.append(K); self.Ds.append(np.asarray(c["D"], np.float32))
            th = np.radians(cfg["max_theta_deg"]); k1, k2, k3, k4 = c["D"]
            th2 = th * th
            lim[cname] = th * (1 + th2 * (k1 + th2 * (k2 + th2 * (k3 + th2 * k4))))      # max distorted radius
        self.W = int(round(next(iter(cams.values()))["width"] * sc))
        self.H = int(round(next(iter(cams.values()))["height"] * sc))
        u, v = np.meshgrid(np.arange(self.W) + 0.5, np.arange(self.H) + 0.5)
        grids = {}
        if self.mode == "equidistant":
            for ci, cname in enumerate(self.cam_names):
                K = self.Ks[ci]
                x, y = (u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]
                th = np.hypot(x, y)                                   # equidistant: radius = theta
                k1, k2, k3, k4 = self.Ds[ci]
                t2 = th * th
                td = th * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
                sc_r = np.where(th > 1e-9, td / np.maximum(th, 1e-9), 1.0)
                # source pixel centre in the area-downscaled original (gsplat convention: +0.5)
                us, vs = x * sc_r * K[0, 0] + K[0, 2] - 0.5, y * sc_r * K[1, 1] + K[1, 2] - 0.5
                g = np.stack([us / (self.W - 1) * 2 - 1, vs / (self.H - 1) * 2 - 1], -1)[None]
                grids[cname] = torch.as_tensor(g, dtype=torch.float32, device=dev)
                lim[cname] = np.radians(cfg["max_theta_deg"])          # undistorted radius limit
        imgs = scan.images()
        self.rgb, self.mask, self.T_cw, self.keys, self.cam = [], [], [], [], []
        for ci, cname in enumerate(self.cam_names):
            if cname not in imgs:
                continue
            K = self.Ks[ci]
            rd = np.hypot((u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1])
            fov = torch.as_tensor(rd < lim[cname], device=dev)
            mfull = torch.as_tensor(masks[cname], device=dev).float()[None, None]
            mlens = F.interpolate(mfull, size=(self.H, self.W), mode="area")
            if cname in grids:
                mlens = F.grid_sample(mlens, grids[cname], mode="bilinear", align_corners=True)
            mlens = mlens[0, 0] > 0.99
            ts, fs = imgs[cname]
            for t, fpath in list(zip(ts, fs))[::cfg["every"]]:
                if not traj.t[0] <= t <= traj.t[-1]:
                    continue
                key = f"{cname}/{os.path.basename(fpath)}"
                img = _decode(image_source(ctx, cname, fpath), dev).float()[None]
                img = F.interpolate(img, size=(self.H, self.W), mode="area")
                if cname in grids:
                    img = F.grid_sample(img, grids[cname], mode="bilinear", align_corners=True)
                img = img[0]
                m = mlens & fov
                sp = seg_mask_path(ctx, cname, fpath)
                if sp is not None:
                    seg = cv2.resize((cv2.imread(sp, cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8), (self.W, self.H),
                                     interpolation=cv2.INTER_NEAREST)
                    segt = torch.as_tensor(seg, device=dev).float()[None, None]
                    if cname in grids:
                        segt = F.grid_sample(segt, grids[cname], mode="nearest", align_corners=True)
                    m = m & ~(segt[0, 0] > 0)
                self.rgb.append(img.permute(1, 2, 0).round().clamp(0, 255).byte().cpu())
                self.mask.append(m.cpu())
                self.T_cw.append(np.linalg.inv(poses.T_world_cam(cname, t, key)).astype(np.float32))
                self.keys.append(f"{key}#0")
                self.cam.append(ci)
        self.T_cw = np.stack(self.T_cw)
        self.K = torch.as_tensor(self.Ks[0])                  # (for code that expects one K)
        log(f"  {len(self.rgb)} fisheye training views ({self.W}x{self.H}, up to {cfg['max_theta_deg']} deg off-axis)")

    def __len__(self):
        return len(self.rgb)

    def get(self, i, dev):
        import torch
        return (self.rgb[i].to(dev, non_blocking=True).float() / 255.0, self.mask[i].to(dev, non_blocking=True),
                torch.as_tensor(self.T_cw[i], device=dev))

    def cam_args(self, i, dev):
        import torch
        c = self.cam[i]
        if self.mode != "ut":
            return {"Ks": torch.as_tensor(self.Ks[c], device=dev)[None], "camera_model": "fisheye"}
        return {"Ks": torch.as_tensor(self.Ks[c], device=dev)[None], "camera_model": "fisheye",
                "radial_coeffs": torch.as_tensor(self.Ds[c], device=dev)[None], "with_ut": True,
                "with_eval3d": self.eval3d}


def init_gaussians(ctx, cfg, dev):
    import torch
    from ..gpu import GridIndex
    from .filter import voxel_first
    src, _ = ctx.latest_cloud("export")
    cl = load_cloud(src, fields={"xyz", "rgb", "colored"})
    xyz = cl["xyz"]
    k = voxel_first(xyz, cfg["init_voxel"], dev)
    xyz, rgb = xyz[k], cl["rgb"][k]
    if len(xyz) > cfg["cap_max"] * 0.8:
        k = np.random.default_rng(0).choice(len(xyz), int(cfg["cap_max"] * 0.8), replace=False)
        xyz, rgb = xyz[k], rgb[k]
    shift = xyz.mean(0)
    X = torch.as_tensor(xyz - shift, dtype=torch.float32, device=dev)
    g = GridIndex(X, max(0.05, cfg["init_voxel"] * 4))
    d = []
    for s in range(0, len(X), 500_000):
        dd, _ = g.knn(torch.arange(s, min(s + 500_000, len(X)), device=dev), k=3)
        d.append(torch.where(torch.isfinite(dd), dd, torch.full_like(dd, cfg["init_voxel"] * 2)).mean(1))
    d = torch.cat(d).clamp(1e-3, 0.5)
    n = len(X)
    sh = torch.zeros((n, (cfg["sh_degree"] + 1) ** 2, 3), device=dev)
    sh[:, 0] = (torch.as_tensor(rgb, device=dev).float() / 255.0 - 0.5) / C0
    params = {
        "means": X,
        "scales": torch.log(d).unsqueeze(1).repeat(1, 3),
        "quats": torch.nn.functional.normalize(torch.rand(n, 4, device=dev), dim=-1),
        "opacities": torch.logit(torch.full((n,), cfg.get("init_opacity", 0.5), device=dev)),
        "sh0": sh[:, :1].contiguous(),
        "shN": sh[:, 1:].contiguous(),
    }
    params = torch.nn.ParameterDict({k: torch.nn.Parameter(v) for k, v in params.items()})
    log(f"  {n:,} Gaussians initialised from the lidar map ({cfg['init_voxel'] * 100:.0f} cm voxels)")
    return params, shift


def write_ply(path, params, shift):
    import torch
    with torch.no_grad():
        xyz = (params["means"].detach().cpu().double().numpy() + shift).astype(np.float32)
        n = len(xyz)
        f_dc = params["sh0"].detach().cpu().reshape(n, -1).numpy()
        f_rest = params["shN"].detach().cpu().transpose(1, 2).reshape(n, -1).numpy()
        op = params["opacities"].detach().cpu().numpy()[:, None]
        sc = params["scales"].detach().cpu().numpy()
        q = torch.nn.functional.normalize(params["quats"].detach(), dim=-1).cpu().numpy()
    cols = ([("x", "f4"), ("y", "f4"), ("z", "f4"), ("nx", "f4"), ("ny", "f4"), ("nz", "f4")]
            + [(f"f_dc_{i}", "f4") for i in range(f_dc.shape[1])]
            + [(f"f_rest_{i}", "f4") for i in range(f_rest.shape[1])]
            + [("opacity", "f4")] + [(f"scale_{i}", "f4") for i in range(3)] + [(f"rot_{i}", "f4") for i in range(4)])
    a = np.zeros(n, dtype=cols)
    a["x"], a["y"], a["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    for i in range(f_dc.shape[1]):
        a[f"f_dc_{i}"] = f_dc[:, i]
    for i in range(f_rest.shape[1]):
        a[f"f_rest_{i}"] = f_rest[:, i]
    a["opacity"] = op[:, 0]
    for i in range(3):
        a[f"scale_{i}"] = sc[:, i]
    for i in range(4):
        a[f"rot_{i}"] = q[:, i]
    with open(path, "wb") as fh:
        hdr = ["ply", "format binary_little_endian 1.0", f"element vertex {n}"] + \
              [f"property float {c}" for c, _ in cols] + ["end_header"]
        fh.write(("\n".join(hdr) + "\n").encode())
        fh.write(a.tobytes())


def run(ctx):
    import torch
    from gsplat import rasterization
    from gsplat.strategy import DefaultStrategy, MCMCStrategy
    from .mapbuild import trajectory_for
    cfg = ctx.cfg["splat"]
    tag = cfg.get("tag") or ""                        # experiments: separate folder + output file
    d = ctx.stage_dir(NAME) if not tag else os.path.join(ctx.work, f"15_splat_{tag}")
    os.makedirs(d, exist_ok=True)
    dev = ctx.device
    torch.manual_seed(0)
    traj = trajectory_for(ctx)
    t0 = time.time()
    views = (FisheyeViews if cfg.get("camera", "pinhole") == "fisheye" else Views)(ctx, cfg, traj, dev)
    log(f"  views prepared in {time.time() - t0:.0f}s")
    params, shift = init_gaussians(ctx, cfg, dev)
    T_shift = np.eye(4, dtype=np.float32)
    T_shift[:3, 3] = shift
    views.T_cw = np.einsum("nij,jk->nik", views.T_cw, T_shift).astype(np.float32)   # into the shifted frame
    # normalise the scene to ~unit size (as gsplat's trainer does): its learning rates and the
    # MCMC exploration noise assume it; training in raw metres over a 40 m lab diverged
    centers = np.linalg.inv(views.T_cw)[:, :3, 3]
    scale = float(np.linalg.norm(centers - centers.mean(0), axis=1).max() * 1.1)
    with torch.no_grad():
        params["means"].data /= scale
        params["scales"].data -= math.log(scale)
    views.T_cw[:, :3, 3] /= scale
    log(f"  scene normalised by {scale:.1f} m")
    max_log_scale = math.log(cfg.get("max_scale_m", 0.5) / scale)
    N = len(views)
    test = [i for i in range(N) if i % cfg["holdout"] == cfg["holdout"] // 2]
    train = [i for i in range(N) if i % cfg["holdout"] != cfg["holdout"] // 2]
    if cfg.get("train_on_all"):            # like commercial tools: every photo trains (the scores then measure fit)
        train = list(range(N))
    lrs = {"means": 1.6e-4 * cfg.get("means_lr_scale", 1.0), "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2,
           "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    opt = {k: torch.optim.Adam([params[k]], lr=lr, eps=1e-15) for k, lr in lrs.items()}
    # per-image colour affine (3x3 + bias), initialised to identity: absorbs auto-exposure
    aff = torch.nn.Parameter(torch.zeros(N, 12, device=dev))
    aff_opt = torch.optim.Adam([aff], lr=cfg["affine_lr"])
    eye = torch.eye(3, device=dev).reshape(-1)
    use_mcmc = cfg.get("strategy", "mcmc") == "mcmc"
    if use_mcmc:
        # exploration noise ~ means lr * noise_lr: meant for sparse SfM starts; with Gaussians that already
        # sit on lidar surfaces it mostly pushes them off and creates floaters, so it is kept small
        strategy = MCMCStrategy(cap_max=cfg["cap_max"], noise_lr=cfg.get("noise_lr", 5e5), refine_start_iter=500,
                                refine_stop_iter=int(cfg["iters"] * 0.8), refine_every=100)
    else:
        strategy = DefaultStrategy(refine_start_iter=500, refine_stop_iter=int(cfg["iters"] * cfg.get("refine_stop_frac", 0.5)),
                                   grow_grad2d=float(cfg.get("grow_grad2d", 0.0002)),
                                   reset_every=3000, refine_every=100, absgrad=cfg.get("absgrad", False))
    state = strategy.initialize_state()
    # per-photo camera pose refinement: one small 6-DoF correction per fisheye frame, shared by its
    # rectified views (applied in the physical camera frame); undoes pose / sync noise that otherwise
    # averages the photos into a blurred splat
    frame_of = {}
    fidx = np.array([frame_of.setdefault(k.rsplit("#", 1)[0], len(frame_of)) for k in views.keys])
    rv = np.stack([np.eye(3) if isinstance(views, FisheyeViews) else
                   view_rotations(cfg["view_yaws_deg"])[int(k.rsplit("#", 1)[1])] for k in views.keys])
    Rv = torch.as_tensor(rv, dtype=torch.float32, device=dev)
    pose_on = bool(cfg.get("pose_opt", False))
    dpose = torch.nn.Parameter(torch.zeros(len(frame_of), 6, device=dev))
    pose_optim = torch.optim.Adam([dpose], lr=float(cfg.get("pose_lr", 1e-5))) if pose_on else None
    from ..lidar_ba import _so3_exp

    def corrected(i, T_cw):
        """T_view' = Tv^T E Tv T_view with E = exp(delta of this photo) in the physical camera frame."""
        if not pose_on:
            return T_cw
        d = dpose[fidx[i]][None]
        E = torch.eye(4, device=dev)
        E = torch.cat([torch.cat([_so3_exp(d[:, :3].double()).float()[0], d[0, 3:, None]], 1), E[3:]], 0)
        Tv = torch.eye(4, device=dev)
        Tv[:3, :3] = Rv[i]
        return Tv.T @ E @ Tv @ T_cw
    K = views.K.to(dev)[None]
    decay = cfg.get("lr_decay_iters") or cfg["iters"]
    sched = torch.optim.lr_scheduler.ExponentialLR(opt["means"], gamma=0.01 ** (1.0 / decay))
    try:                                              # perceptual metric, if installed (weights cached offline)
        import lpips
        lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    except Exception:
        lp = None
    lap = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32, device=dev).view(1, 1, 3, 3)

    def sharp(x, m):                                  # mean |Laplacian| of luminance inside the mask
        g = (x * torch.tensor([0.299, 0.587, 0.114], device=dev)).sum(-1)[None, None]
        return float(torch.nn.functional.conv2d(g, lap, padding=1)[0, 0].abs()[m].mean())

    extra = {}

    def evaluate(idx, save_dir=None):
        ps, ss, ls, sr = [], [], [], []
        with torch.no_grad():
            colors = torch.cat([params["sh0"], params["shN"]], 1)
            for i in idx:
                gt, mask, T_cw = views.get(i, dev)
                img, _, _ = rasterization(params["means"], params["quats"], torch.exp(params["scales"]),
                                          torch.sigmoid(params["opacities"]), colors, T_cw[None],
                                          width=views.W, height=views.H, sh_degree=cfg["sh_degree"],
                                          packed=views.packed, near_plane=0.05 / scale, **views.cam_args(i, dev))
                img = img[0].clamp(0, 1)
                P, G = img[mask], gt[mask]
                Xa = torch.cat([P, torch.ones(len(P), 1, device=dev)], 1)
                sol = torch.linalg.lstsq(Xa, G).solution
                img = (torch.cat([img, torch.ones_like(img[..., :1])], -1) @ sol).clamp(0, 1)
                mse = (((img - gt) ** 2)[mask]).mean()
                ps.append(float(10 * torch.log10(1 / mse)))
                sm = ssim(img.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])[0].mean(0)
                ss.append(float(sm[mask].mean()))
                if save_dir is not None:
                    sr.append(sharp(img, mask) / max(sharp(gt, mask), 1e-6))
                    if lp is not None:
                        m3 = mask[..., None].float()
                        a = (img * m3 + gt * (1 - m3)).permute(2, 0, 1)[None] * 2 - 1
                        ls.append(float(lp(a, gt.permute(2, 0, 1)[None] * 2 - 1)))
                if save_dir and len(ps) <= 4:
                    import cv2
                    side = torch.cat([gt, img], 1).mul(255).byte().cpu().numpy()[:, :, ::-1]
                    cv2.imwrite(os.path.join(save_dir, f"test_{len(ps)}.jpg"), side)
        if save_dir is not None:
            extra["sharpness"] = float(np.mean(sr)) if sr else None
            extra["lpips"] = float(np.mean(ls)) if ls else None
        return float(np.mean(ps)), float(np.mean(ss)) if ss else None

    rng = np.random.default_rng(0)
    t1 = time.time()
    ema = 0.0
    for it in range(cfg["iters"]):
        i = int(train[rng.integers(len(train))])
        gt, mask, T_cw = views.get(i, dev)
        means, quats = params["means"], params["quats"]
        if pose_on and it >= cfg.get("pose_start", 500):
            # equivalent to correcting the camera, but done by moving the Gaussians with
            # G = T_cw^-1 M T_cw and rendering from the original camera: the pose gradient then
            # comes from a parallel sum over Gaussians instead of gsplat's per-Gaussian atomic
            # accumulation into one view matrix (10x slower)
            G = torch.linalg.inv(T_cw) @ corrected(i, T_cw)
            means = means @ G[:3, :3].T + G[:3, 3]
            w = 0.5 * torch.stack([G[2, 1] - G[1, 2], G[0, 2] - G[2, 0], G[1, 0] - G[0, 1]])
            qg = torch.cat([torch.ones(1, device=dev), 0.5 * w])
            qg = qg / qg.norm()
            a0, a1, a2, a3 = qg
            b0, b1, b2, b3 = quats.unbind(-1)
            quats = torch.stack([a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3, a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
                                 a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1, a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0], -1)
        sh_deg = min(cfg["sh_degree"], it // 1000)
        colors = torch.cat([params["sh0"], params["shN"]], 1)
        img, alpha, info = rasterization(means, quats, torch.exp(params["scales"]),
                                         torch.sigmoid(params["opacities"]), colors, T_cw[None],
                                         width=views.W, height=views.H, sh_degree=sh_deg, packed=views.packed,
                                         absgrad=cfg.get("absgrad", False), near_plane=0.05 / scale,
                                         **views.cam_args(i, dev))
        img = img[0]
        A = (aff[i, :9] + eye).view(3, 3)
        if cfg.get("affine", True):
            img = img @ A.T + aff[i, 9:]
        m = mask.unsqueeze(-1).float()
        l1 = ((img - gt).abs() * m).sum() / (m.sum() * 3).clamp_min(1)
        s = ssim(img.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])
        ls = 1 - (s * m.permute(2, 0, 1)[None]).sum() / (m.sum() * 3).clamp_min(1)
        loss = 0.8 * l1 + 0.2 * ls
        loss = loss + cfg["opacity_reg"] * torch.sigmoid(params["opacities"]).mean() \
            + cfg["scale_reg"] * torch.exp(params["scales"]).mean()
        strategy.step_pre_backward(params, opt, state, it, info)
        loss.backward()
        for o in opt.values():
            o.step()
            o.zero_grad(set_to_none=True)
        aff_opt.step()
        aff_opt.zero_grad(set_to_none=True)
        if pose_optim is not None and it >= cfg.get("pose_start", 500):
            pose_optim.step()
        if pose_optim is not None:
            pose_optim.zero_grad(set_to_none=True)
        sched.step()
        if use_mcmc:
            strategy.step_post_backward(params, opt, state, it, info, lr=sched.get_last_lr()[0])
        else:
            strategy.step_post_backward(params, opt, state, it, info, packed=views.packed)
        with torch.no_grad():
            # keep every Gaussian a sane size: a few huge ones (or ones right in front of a camera)
            # cover thousands of tiles and overflow the rasteriser's intersection buffers
            params["scales"].data.clamp_(max=max_log_scale)
            bad = ~torch.isfinite(params["means"]).all(1) | ~torch.isfinite(params["scales"]).all(1)
            if bad.any():
                params["opacities"].data[bad] = -10.0
                params["means"].data[bad] = 0.0
                params["scales"].data[bad] = math.log(1e-3)
        ema = loss.item() if it == 0 else 0.98 * ema + 0.02 * loss.item()   # noqa: F821
        if cfg.get("eval_every") and it % cfg["eval_every"] == 0 and it > 0:
            log(f"  iter {it:6d}  held-out PSNR {evaluate(test[::4])[0]:.2f} dB")
        if it % 2000 == 0 or it == cfg["iters"] - 1:
            log(f"  iter {it:6d}  loss (avg) {ema:.4f}  gaussians {len(params['means']):,}  "
                f"{(it + 1) / (time.time() - t1):.1f} it/s")
    train_time = time.time() - t1
    if pose_on:
        with torch.no_grad():
            dp = dpose.detach()
            extra["pose_rot_deg_median"] = float(torch.rad2deg(dp[:, :3].norm(dim=1)).median())
            extra["pose_trans_mm_median"] = float(dp[:, 3:].norm(dim=1).median() * scale * 1000)
        log(f"  pose refinement: median {extra['pose_rot_deg_median']:.3f} deg, {extra['pose_trans_mm_median']:.1f} mm per photo")

    # ---- evaluation on held-out views (per-image colour affine fitted by least squares,
    # since held-out images have no learned exposure correction)
    psnrs, ssims = evaluate(test, save_dir=d)
    from .export import output_dir
    out = os.path.join(output_dir(ctx), f"splat_{tag}.ply" if tag else "splat.ply")
    with torch.no_grad():                                    # back to metres
        params["means"].data *= scale
        params["scales"].data += math.log(scale)
    write_ply(out, params, shift)
    rep = {"views_train": len(train), "views_test": len(test), "gaussians": int(len(params["means"])),
           "iterations": cfg["iters"], "train_seconds": round(train_time, 1),
           "psnr": psnrs, "ssim": ssims, "lpips": extra.get("lpips"), "sharpness": extra.get("sharpness"),
           "pose_rot_deg_median": extra.get("pose_rot_deg_median"), "pose_trans_mm_median": extra.get("pose_trans_mm_median"),
           "file": out}
    write_json(os.path.join(d, "report.json"), rep)
    log(f"splat: {rep['gaussians']:,} Gaussians, held-out PSNR {rep['psnr']:.2f} dB, SSIM {rep['ssim']:.3f}, "
        f"LPIPS {rep['lpips'] if rep['lpips'] is None else round(rep['lpips'], 3)}, sharpness {rep['sharpness']:.2f}, "
        f"trained in {train_time / 60:.1f} min -> {out}")

"""Score Gaussian splats against held-out photos, all on the same views (needs a GPU).

    tools/splat_compare.py WORK [--splat tag=file.ply|file.spz ...]
                                [--ref tag=a.spz,b.spz,... --ref-poses poses.csv --ref-frame RFU]

Every splat is rendered from the views held out of WORK's splat training (same rectified
1200 px views, same masks), colour-matched per image (least squares, as auto-exposure differs),
then registered to the photo (sub-pixel affine, ECC) so small camera-calibration differences do
not decide the result. Reported: PSNR / SSIM / LPIPS before and after registration, and
sharpness = fine detail of the render / fine detail of the photo.

--ref adds a splat from other software made from the same scan (e.g. XGRIDS LCC2 exports
contain plain SPZ tiles; pass the full-detail ones). It is moved into WORK's map frame with
the rigid transform that aligns its trajectory (--ref-poses, TUM-like: t x y z qw qx qy qz) to
ours, and rendered from those poses (its own training poses). --ref-frame: axis convention
the SPZ was written in (RFU = stored in that software's z-up map frame, as XGRIDS does; RUB =
the SPZ spec).
"""
import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work")
    ap.add_argument("--splat", action="append", default=[], metavar="TAG=FILE",
                    help="our splats to score (default: output/splat.ply)")
    ap.add_argument("--ref", help="TAG=a.spz,b.spz,... splat from other software")
    ap.add_argument("--ref-poses", help="that software's trajectory (t x y z qw qx qy qz)")
    ap.add_argument("--ref-frame", default="RFU", choices=["RFU", "RUB", "RDF"])
    ap.add_argument("--out", help="output folder (default WORK/eval_splats)")
    ap.add_argument("--max-views", type=int, default=0, help="limit held-out views (0 = all)")
    a = ap.parse_args()

    import cv2
    import torch
    from gsplat import rasterization
    from scipy.spatial.transform import Rotation
    from openlixel import splat_io
    from openlixel.config import load_config
    from openlixel.pipeline import Context
    from openlixel.stages.sfm import PoseCorrector
    from openlixel.stages.slam import umeyama
    from openlixel.stages.splat import Views, ssim, view_rotations
    from openlixel.util import Trajectory
    dev = torch.device("cuda")
    work = os.path.abspath(a.work)
    out = a.out or os.path.join(work, "eval_splats")
    os.makedirs(out, exist_ok=True)
    cfg = load_config()
    scfg = cfg["splat"]
    ctx = Context(json.load(open(os.path.join(work, "01_ingest", "metadata.json")))["xbin"], work, cfg)
    tr = Trajectory.load_tum(os.path.join(work, "03_slam", "trajectory.tum"))
    views = Views(ctx, scfg, tr, dev)
    test = [i for i in range(len(views)) if i % scfg["holdout"] == scfg["holdout"] // 2]
    if a.max_views:
        test = test[:: max(1, len(test) // a.max_views)]
    print(f"{len(views)} views, scoring {len(test)} held out", flush=True)
    cams = {c["name"]: c for c in ctx.scan().cal.cameras}
    rots = view_rotations(scfg["view_yaws_deg"])
    pc = PoseCorrector(ctx, tr, cams)

    def load(path):
        return splat_io.read_ply(path) if path.endswith(".ply") else splat_io.read_spz(path, frame="RUB")

    def to_t(s):
        f = lambda x: torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32, device=dev)
        deg = splat_io.sh_degree_of(s)
        sh = f(s["f_dc"])[:, None]
        if deg:
            sh = torch.cat([sh, f(s["f_rest"])], 1)
        return dict(means=f(s["xyz"]), quats=f(s["rot"]), scales=torch.exp(f(s["scale"])),
                    opacities=torch.sigmoid(f(s["opacity"])), colors=sh, deg=deg, n=len(s["xyz"]))

    models = {}
    splats = a.splat or [f"OpenLixel={os.path.join(work, 'output', 'splat.ply')}"]
    for item in splats:
        tag, path = item.split("=", 1)
        models[tag] = (to_t(load(path)), None)
    if a.ref:
        tag, files = a.ref.split("=", 1)
        parts = [splat_io.read_spz(f, frame=a.ref_frame) for f in files.split(",")]
        ref = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        st = np.loadtxt(a.ref_poses, comments="#")
        tr_ref = Trajectory(st[:, 0], st[:, 1:4], st[:, [5, 6, 7, 4]])
        t = tr.t[(tr.t > tr_ref.t[0]) & (tr.t < tr_ref.t[-1])]
        R, tt = umeyama(tr_ref.at(t)[1], tr.at(t)[1])
        e = np.linalg.norm(tr_ref.at(t)[1] @ R.T + tt - tr.at(t)[1], axis=1)
        print(f"{tag}: trajectory aligned to ours, residual RMSE {np.sqrt((e ** 2).mean()) * 1000:.1f} mm", flush=True)
        ref["xyz"] = (ref["xyz"].astype(np.float64) @ R.T + tt).astype(np.float32)
        q = (Rotation.from_matrix(R) * Rotation.from_quat(ref["rot"][:, [1, 2, 3, 0]])).as_quat()
        ref["rot"] = q[:, [3, 0, 1, 2]].astype(np.float32)
        if splat_io.sh_degree_of(ref):
            ref["f_rest"] = np.einsum("kj,njc->nkc", splat_io.sh_rotation(R, splat_io.sh_degree_of(ref)), ref["f_rest"])
        T_a = np.eye(4)
        T_a[:3, :3], T_a[:3, 3] = R, tt
        models[tag] = (to_t(ref), (tr_ref, T_a))
    for k, (m, _) in models.items():
        print(f"  {k}: {m['n']:,} Gaussians, SH degree {m['deg']}", flush=True)

    def T_cw(i, refpose):
        key, vi = views.keys[i].rsplit("#", 1)
        cam, fn = key.split("/", 1)
        Tv = np.eye(4)
        Tv[:3, :3] = rots[int(vi)]
        if refpose is None:
            T = pc.T_world_cam(cam, float(fn[:-4]), key) @ Tv
        else:
            T = refpose[1] @ refpose[0].T_at(float(fn[:-4])) @ cams[cam]["T_imu_cam"] @ Tv
        return torch.as_tensor(np.linalg.inv(T), dtype=torch.float32, device=dev)

    import lpips
    lp = lpips.LPIPS(net="alex", verbose=False).to(dev)
    K = views.K.to(dev)[None]

    def metrics(img, gt, mask):
        m3 = mask[..., None].float()
        mse = (((img - gt) ** 2)[mask]).mean()
        sm = ssim(img.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])[0].mean(0)
        x = (img * m3 + gt * (1 - m3)).permute(2, 0, 1)[None] * 2 - 1
        return [float(10 * torch.log10(1 / mse)), float(sm[mask].mean()), float(lp(x, gt.permute(2, 0, 1)[None] * 2 - 1))]

    def detail(x, mask):
        return float(np.abs(cv2.Laplacian(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), cv2.CV_32F, ksize=3))[mask].mean())

    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5)
    res = {k: [] for k in models}
    sides = []
    with torch.no_grad():
        for n, i in enumerate(test):
            gt, mask, _ = views.get(i, dev)
            gtn, mk = gt.cpu().numpy().astype(np.float32), mask.cpu().numpy()
            gtg = cv2.cvtColor(gtn, cv2.COLOR_RGB2GRAY)
            d_gt = max(detail(gtn, mk), 1e-6)
            row = [gt]
            for k, (m, refpose) in models.items():
                img, _, _ = rasterization(m["means"], m["quats"], m["scales"], m["opacities"], m["colors"],
                                          T_cw(i, refpose)[None], K, views.W, views.H, sh_degree=m["deg"],
                                          packed=True, near_plane=0.05)
                img = img[0].clamp(0, 1)
                P, G = img[mask], gt[mask]
                sol = torch.linalg.lstsq(torch.cat([P, torch.ones(len(P), 1, device=dev)], 1), G).solution
                img = (torch.cat([img, torch.ones_like(img[..., :1])], -1) @ sol).clamp(0, 1)
                r = metrics(img, gt, mask)
                imn = img.cpu().numpy().astype(np.float32)
                W2 = np.eye(2, 3, dtype=np.float32)
                try:
                    _, W2 = cv2.findTransformECC(gtg, cv2.cvtColor(imn, cv2.COLOR_RGB2GRAY), W2, cv2.MOTION_AFFINE,
                                                 crit, mk.astype(np.uint8), 5)
                except cv2.error:
                    pass
                h, w = mk.shape
                al = cv2.warpAffine(imn, W2, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
                mk2 = mk & (cv2.warpAffine(np.ones_like(mk, np.uint8), W2, (w, h),
                                           flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0)
                r += metrics(torch.as_tensor(al, device=dev), gt, torch.as_tensor(mk2, device=dev))
                r.append(detail(al, mk2) / d_gt)
                r.append(float(math.hypot(W2[0, 2] + (W2[0, 0] - 1) * w / 2 + W2[0, 1] * h / 2,
                                          W2[1, 2] + W2[1, 0] * w / 2 + (W2[1, 1] - 1) * h / 2)))
                res[k].append(r)
                row.append(torch.as_tensor(al, device=dev))
            if n % max(1, len(test) // 8) == 0 and len(sides) < 8:
                sides.append(torch.cat(row, 1))
            if n % 50 == 0:
                print(f"  {n}/{len(test)}", flush=True)

    names = ["psnr", "ssim", "lpips", "psnr_reg", "ssim_reg", "lpips_reg", "sharpness", "shift_px"]
    summary = {k: dict(zip(names, map(float, np.mean(v, 0)))) for k, v in res.items()}
    print(f"\n{len(test)} held-out views (LPIPS: lower is better; sharpness: render detail / photo detail)")
    print(f"{'splat':22s} | {'PSNR':>6s} {'SSIM':>6s} {'LPIPS':>6s} | registered: {'PSNR':>6s} {'SSIM':>6s} {'LPIPS':>6s} | {'sharp':>5s} {'shift':>5s}")
    for k, s in summary.items():
        print(f"{k:22s} | {s['psnr']:6.2f} {s['ssim']:6.3f} {s['lpips']:6.3f} | registered: {s['psnr_reg']:6.2f} "
              f"{s['ssim_reg']:6.3f} {s['lpips_reg']:6.3f} | {s['sharpness']:5.2f} {s['shift_px']:5.2f}")
    json.dump({"views": len(test), "splats": summary}, open(os.path.join(out, "summary.json"), "w"), indent=1)
    for k, s in enumerate(sides):
        cv2.imwrite(os.path.join(out, f"side_{k}.jpg"), s.mul(255).byte().cpu().numpy()[:, :, ::-1])
    print(f"side-by-sides (photo | {' | '.join(models)}) in {out}")


if __name__ == "__main__":
    main()

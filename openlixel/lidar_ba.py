"""Joint lidar bundle adjustment (BALM-style plane adjustment) on the GPU, written from
scratch in PyTorch.

Every lidar frame gets a small 6-DoF correction. The map is cut into voxels; in each voxel
that lies on a plane and was seen by several frames, the cost is the smallest eigenvalue of
the covariance of all its points (from all frames) - the mean squared distance of the points
to their best plane. Summed over voxels and minimised jointly over all frame corrections
(autograd + Adam), with a smoothness term between consecutive frames, this pulls every pass
over the same surfaces into alignment. Each voxel pools thousands of points from many
frames, so the lidar's range noise averages out and only true misalignment drives the
corrections (per-frame map-to-scan refinement chased the noise instead)."""
import math

import numpy as np

from .util import Trajectory, log


def _so3_exp(w):
    import torch
    th = w.norm(dim=1, keepdim=True)
    small = th < 1e-8
    k = w / th.clamp_min(1e-8)
    K = torch.zeros(len(w), 3, 3, device=w.device, dtype=w.dtype)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0] = -k[:, 2], k[:, 1], k[:, 2]
    K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 0], -k[:, 1], k[:, 0]
    th3 = th.unsqueeze(2)
    I = torch.eye(3, device=w.device, dtype=w.dtype).expand_as(K)
    R = I + torch.sin(th3) * K + (1 - torch.cos(th3)) * (K @ K)
    # first-order for tiny rotations (keeps gradients well defined at zero)
    W = torch.zeros_like(K)
    W[:, 0, 1], W[:, 0, 2], W[:, 1, 0] = -w[:, 2], w[:, 1], w[:, 2]
    W[:, 1, 2], W[:, 2, 0], W[:, 2, 1] = -w[:, 0], -w[:, 1], w[:, 0]
    return torch.where(small.unsqueeze(2), I + W, R)


def _lambda_min(C):
    """Smallest eigenvalue of symmetric 3x3 matrices, differentiable (closed form, guarded)."""
    import torch
    a, b, c = C[:, 0, 0], C[:, 1, 1], C[:, 2, 2]
    d, e, f = C[:, 0, 1], C[:, 1, 2], C[:, 0, 2]
    q = (a + b + c) / 3
    p2 = (a - q) ** 2 + (b - q) ** 2 + (c - q) ** 2 + 2 * (d * d + e * e + f * f)
    p = torch.sqrt(p2 / 6 + 1e-30)
    I = torch.eye(3, device=C.device, dtype=C.dtype)
    B = (C - q.view(-1, 1, 1) * I) / p.view(-1, 1, 1)
    r = (torch.linalg.det(B) / 2).clamp(-1 + 1e-9, 1 - 1e-9)
    phi = torch.acos(r) / 3
    return q + 2 * p * torch.cos(phi + 2 * math.pi / 3)


def bundle_adjust(scan, traj, device, rounds=4, steps=80, voxel=0.4, frame_voxel=0.08, max_range=30.0,
                  min_points=40, min_frames=3, planar=0.12, smooth=1.0, lr=2e-4):
    """-> (refined Trajectory, stats dict)."""
    import torch
    from .gpu import hash3
    from .stages.mapbuild import deskew
    dev = device
    cl = deskew(scan, traj, dev, 0.5, max_range, 1)
    xyz, fr = cl["xyz"], cl["frame"].astype(np.int64)
    c = xyz.mean(0)
    P = torch.as_tensor(xyz - c, dtype=torch.float32, device=dev)
    F = torch.as_tensor(fr, device=dev)
    # thin each frame to ~frame_voxel spacing (keeps the problem small, removes duplicates)
    kk = torch.floor(P / frame_voxel).long()
    # frame id + voxel index (11 bits per axis = 164 m window at 8 cm; a frame spans <= 2 x max_range)
    key = (F << 33) | ((kk[:, 0] & 0x7FF) << 22) | ((kk[:, 1] & 0x7FF) << 11) | (kk[:, 2] & 0x7FF)
    _, inv = torch.unique(key, return_inverse=True)
    first = torch.full((int(inv.max()) + 1,), len(P), dtype=torch.long, device=dev)
    first.scatter_reduce_(0, inv, torch.arange(len(P), device=dev), reduce="amin")
    P, F = P[first], F[first]
    nf = scan.n_frames
    o = torch.zeros(nf, 3, device=dev).index_add_(0, F, P) / \
        torch.zeros(nf, device=dev).index_add_(0, F, torch.ones(len(P), device=dev)).clamp_min(1).unsqueeze(1)
    Q = (P - o[F]).double()                                         # points relative to their frame centroid
    oD = o.double()
    xi = torch.zeros(nf, 6, dtype=torch.float64, device=dev, requires_grad=True)
    opt = torch.optim.Adam([xi], lr=lr)
    log(f"  BA: {len(P):,} points from {nf} frames")
    stats = []

    def transform():
        R = _so3_exp(xi[:, :3])
        return (R[F] @ Q.unsqueeze(2)).squeeze(2) + oD[F] + xi[F, 3:]

    for rnd in range(rounds):
        with torch.no_grad():
            X = transform()
            v = torch.floor(X / voxel).long()
            vk = hash3(v)
            uv, vid = torch.unique(vk, return_inverse=True)
            nv = len(uv)
            cnt = torch.zeros(nv, device=dev).index_add_(0, vid, torch.ones(len(X), device=dev))
            # frames per voxel
            pair = torch.unique(vid * (nf + 1) + F)
            nfr = torch.zeros(nv, device=dev).index_add_(0, pair // (nf + 1), torch.ones(len(pair), device=dev))
            S1 = torch.zeros(nv, 3, dtype=torch.float64, device=dev).index_add_(0, vid, X)
            S2 = torch.zeros(nv, 3, 3, dtype=torch.float64, device=dev).index_add_(0, vid, X.unsqueeze(2) * X.unsqueeze(1))
            n = cnt.double().clamp_min(1)
            C = S2 / n.view(-1, 1, 1) - (S1 / n.unsqueeze(1)).unsqueeze(2) * (S1 / n.unsqueeze(1)).unsqueeze(1)
            ev = torch.linalg.eigvalsh(C.cpu()).to(dev)              # selection only: CPU is fine
            good = (cnt >= min_points) & (nfr >= min_frames) & (ev[:, 0] < planar * ev[:, 1]) & (ev[:, 1] > 0.05 * ev[:, 2])
            gv = torch.nonzero(good).squeeze(1)
            remap = torch.full((nv,), -1, dtype=torch.long, device=dev)
            remap[gv] = torch.arange(len(gv), device=dev)
            pv = remap[vid]
            use = pv >= 0
            idx_pts, pv = torch.nonzero(use).squeeze(1), pv[use]
            ng = len(gv)
            w = cnt[gv].double()
        log(f"  BA round {rnd + 1}: {ng:,} planar voxels ({use.float().mean().item() * 100:.0f}% of points)")
        for it in range(steps):
            opt.zero_grad()
            R = _so3_exp(xi[:, :3])
            Fi = F[idx_pts]
            X = (R[Fi] @ Q[idx_pts].unsqueeze(2)).squeeze(2) + oD[Fi] + xi[Fi, 3:]
            S1 = torch.zeros(ng, 3, dtype=torch.float64, device=dev).index_add(0, pv, X)
            S2 = torch.zeros(ng, 3, 3, dtype=torch.float64, device=dev).index_add(0, pv, X.unsqueeze(2) * X.unsqueeze(1))
            mu = S1 / w.unsqueeze(1)
            C = S2 / w.view(-1, 1, 1) - mu.unsqueeze(2) * mu.unsqueeze(1)
            lam = _lambda_min(C).clamp_min(0)
            plane = (lam * w).sum() / w.sum() * 1e6                   # mm^2
            d = xi[1:] - xi[:-1]
            reg = smooth * ((d[:, :3] * 10.0) ** 2 + d[:, 3:] ** 2).sum() * 1e6 / nf   # rad weighted as 10 m
            loss = plane + reg
            loss.backward()
            opt.step()
            with torch.no_grad():                                      # gauge: no global drift of the corrections
                xi -= xi.mean(0, keepdim=True)
            if it == 0:
                p0 = plane.item()
        stats.append({"round": rnd + 1, "voxels": ng, "plane_rms_mm_before": math.sqrt(p0),
                      "plane_rms_mm_after": math.sqrt(plane.item())})
        log(f"    plane RMS {math.sqrt(p0):.2f} -> {math.sqrt(plane.item()):.2f} mm")

    # apply the per-frame corrections to the trajectory (world frame)
    with torch.no_grad():
        Rc = _so3_exp(xi[:, :3]).cpu().numpy()
        tc = (oD + xi[:, 3:] - (_so3_exp(xi[:, :3]) @ oD.unsqueeze(2)).squeeze(2)).cpu().numpy()
    tc = tc + c - np.einsum("nij,j->ni", Rc, c)                         # undo the centring
    Rw, pw = traj.at(traj.t)
    T = scan.frame_ts
    j = np.clip(np.searchsorted(T, traj.t), 1, len(T) - 1)
    fi = np.where(np.abs(T[j - 1] - traj.t) < np.abs(T[j] - traj.t), j - 1, j)
    from scipy.spatial.transform import Rotation
    Rn = np.einsum("nij,njk->nik", Rc[fi], Rw)
    pn = np.einsum("nij,nj->ni", Rc[fi], pw) + tc[fi]
    mv = np.linalg.norm(xi[:, 3:].detach().cpu().numpy(), axis=1)
    log(f"  BA corrections: median {np.median(mv) * 1000:.1f} mm, p95 {np.percentile(mv, 95) * 1000:.1f} mm")
    return Trajectory(traj.t, pn, Rotation.from_matrix(Rn).as_quat()), stats

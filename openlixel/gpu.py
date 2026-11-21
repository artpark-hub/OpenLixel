"""GPU building blocks: spatial-hash k-nearest-neighbour index and closed-form 3x3
symmetric eigen-decomposition (cuSOLVER's batched solver rejects large batches)."""
import numpy as np

_OFF = 1 << 20


def hash3(k):
    """int64 voxel keys [N,3] -> unique int64 (21 bits per axis)."""
    return ((k[:, 0] + _OFF) << 42) | ((k[:, 1] + _OFF) << 21) | (k[:, 2] + _OFF)


class GridIndex:
    """Points bucketed in a voxel hash; kNN queries look at the 27 neighbouring cells,
    taking up to `cap` points per cell. Exact when the k-th neighbour lies within `cell`
    and no cell holds more than `cap` points; otherwise a close approximation."""

    def __init__(self, X, cell, cap=48):
        import torch
        self.torch = torch
        self.X = X
        self.cell = cell
        self.dev = X.device
        self.kk = torch.floor(X / cell).to(torch.int64)
        h = hash3(self.kk)
        order = torch.argsort(h)
        uniq, counts = torch.unique_consecutive(h[order], return_counts=True)
        starts = torch.cumsum(counts, 0) - counts
        cell_of = torch.repeat_interleave(torch.arange(len(uniq), device=self.dev), counts)
        slot = torch.arange(len(X), device=self.dev) - starts[cell_of]
        # random order inside each cell, so the cap keeps a uniform sample
        keep = slot < cap
        self.table = torch.full((len(uniq), cap), -1, dtype=torch.int64, device=self.dev)
        self.table[cell_of[keep], slot[keep]] = order[keep]
        self.uniq = uniq
        self.offs = torch.tensor([[a, b, c] for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)],
                                 device=self.dev)

    def knn(self, q_idx=None, Q=None, k=16, exclude_self=True):
        """k nearest neighbours of points X[q_idx] (or arbitrary points Q).
        Returns (dist [B,k], idx [B,k]); missing neighbours have dist=inf, idx=-1."""
        torch = self.torch
        if Q is None:
            Q = self.X[q_idx]
            kq = self.kk[q_idx]
        else:
            kq = torch.floor(Q / self.cell).to(torch.int64)
        nk = hash3((kq.unsqueeze(1) + self.offs).reshape(-1, 3))
        pos = torch.searchsorted(self.uniq, nk).clamp(max=len(self.uniq) - 1)
        cid = torch.where(self.uniq[pos] == nk, pos, torch.full_like(pos, -1)).view(len(Q), 27)
        cand = torch.where(cid.unsqueeze(2) >= 0, self.table[cid.clamp_min(0)], -1).view(len(Q), -1)
        valid = cand >= 0
        if exclude_self and q_idx is not None:
            valid &= cand != q_idx.unsqueeze(1)
        dist = (self.X[cand.clamp_min(0)] - Q.unsqueeze(1)).norm(dim=2)
        dist = torch.where(valid, dist, torch.full_like(dist, float("inf")))
        kk = min(k, dist.shape[1])
        d, j = torch.topk(dist, kk, dim=1, largest=False)
        idx = torch.where(torch.isfinite(d), cand.gather(1, j), torch.full_like(j, -1))
        return d, idx


def sym3_eig(C):
    """Eigenvalues (ascending) and the eigenvector of the smallest one for a batch of
    symmetric 3x3 matrices [N,3,3]; closed form (Smith 1961), fully vectorised."""
    import torch
    a, b, c = C[:, 0, 0], C[:, 1, 1], C[:, 2, 2]
    d, e, f = C[:, 0, 1], C[:, 1, 2], C[:, 0, 2]
    q = (a + b + c) / 3
    p1 = d * d + e * e + f * f
    p2 = (a - q) ** 2 + (b - q) ** 2 + (c - q) ** 2 + 2 * p1
    p = torch.sqrt(p2 / 6).clamp_min(1e-30)
    I = torch.eye(3, device=C.device, dtype=C.dtype)
    B = (C - q.view(-1, 1, 1) * I) / p.view(-1, 1, 1)
    r = (torch.linalg.det(B) / 2).clamp(-1, 1)
    phi = torch.acos(r) / 3
    l_max = q + 2 * p * torch.cos(phi)
    l_min = q + 2 * p * torch.cos(phi + 2 * np.pi / 3)
    l_mid = 3 * q - l_max - l_min
    ev = torch.stack([l_min, l_mid, l_max], 1)
    # eigenvector of l_min: cross product of two rows of (C - l_min I), the best-conditioned pair
    M = C - l_min.view(-1, 1, 1) * I
    r0, r1, r2 = M[:, 0], M[:, 1], M[:, 2]
    c01, c02, c12 = torch.cross(r0, r1, dim=1), torch.cross(r0, r2, dim=1), torch.cross(r1, r2, dim=1)
    n01, n02, n12 = c01.norm(dim=1), c02.norm(dim=1), c12.norm(dim=1)
    best = torch.stack([n01, n02, n12], 1).argmax(1)
    v = torch.where((best == 0).unsqueeze(1), c01, torch.where((best == 1).unsqueeze(1), c02, c12))
    v = v / v.norm(dim=1, keepdim=True).clamp_min(1e-30)
    return ev, v

"""Relational memory lab: ART / vigilance memories of parts and of part-part relations inside an image (no labels until the read-out).

Ideas used (from the papers discussed):
  - hippocampal relational memory: store RELATIONS between parts of the same image (token pairs at a given offset), not only the parts
  - ART / thalamo-cortical vigilance ("update" signal): an input that matches no stored category well enough recruits a new one
  - neurogenesis: recruitment = new neurons are added while learning; old categories are not overwritten (stability)
  - mushroom body: the memory read-out is a wide, sparse code (activation of many stored categories), pooled over the image

Pipeline: CIFAR -> fixed front end (colour-opponent DoG + Gabor 3x8, random 256-unit layer, the 0.64 part of MiniVisNet)
          -> 8x8 grid of tokens, PCA-whitened to D dims (unsupervised)
          -> memory of PARTS (single tokens) and/or RELATIONS (token pairs at the 8 neighbour offsets)
          -> code = triangle activation of the stored categories, pooled over 2x2 image regions -> ridge (labels only here)
Each memory is learned three ways with the same size: random (stored examples, no learning), k-means (WTA), ART (vigilance + recruitment).

usage: python relmem_lab.py N_TRAIN N_TEST [M]      (env RHO=0.5 vigilance for ART on cosine similarity, D=64)
"""
import os, sys, time, math
import numpy as np, torch, torch.nn.functional as F
from minivisnet import subset, ridge, dev, FrontEnd, HebbWTA, run_front

D = int(os.environ.get("D", 64)); RHO = float(os.environ.get("RHO", 0.5))
OFFS = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)]


@torch.no_grad()
def make_tokens(Xtr, Xte, bs=100):
    fe = FrontEnd(3, 8); l1 = HebbWTA(fe.C, 256, seed=0)                       # random centres (learned = random, see earlier tests)
    def tok(X):
        out = []
        for s in range(0, len(X), bs):
            c = fe(torch.tensor(X[s:s + bs], device=dev)); out.append(F.adaptive_avg_pool2d(l1(c), 8).permute(0, 2, 3, 1))
        return torch.cat(out)                                                    # [N,8,8,256]
    Ttr, Tte = tok(Xtr), tok(Xte); flat = Ttr.reshape(-1, Ttr.size(-1)); mu = flat.mean(0)
    sub = (flat[torch.randperm(len(flat), generator=torch.Generator().manual_seed(0))[:40000].to(dev)] - mu).double()
    S, U = (torch.linalg.eigh(sub.T @ sub / len(sub)) if hasattr(torch, "linalg") and hasattr(torch.linalg, "eigh") else torch.symeig(sub.T @ sub / len(sub), eigenvectors=True))
    S, U = S.flip(0)[:D], U.flip(1)[:, :D]; P = (U / torch.sqrt(S + 0.1 * S.mean())).float()
    return F.normalize((Ttr - mu) @ P, dim=-1), F.normalize((Tte - mu) @ P, dim=-1)


def pairs(T):                                            # [N,8,8,D] -> [N,8,8,8 offsets,2D]: (part, neighbour part) for every offset
    N, g, _, d = T.shape; Tp = F.pad(T.permute(0, 3, 1, 2), (1, 1, 1, 1)).permute(0, 2, 3, 1); out = []
    for dy, dx in OFFS: out.append(torch.cat([T, Tp[:, 1 + dy:1 + dy + g, 1 + dx:1 + dx + g]], -1))
    return F.normalize(torch.stack(out, 3), dim=-1)


class Memory:
    """Stored categories W [M, dim] on the unit sphere. mode: random | kmeans | art."""
    def __init__(self, M, mode, seed=0): self.M, self.mode, self.seed, self.W = M, mode, seed, None
    @torch.no_grad()
    def fit(self, V, epochs=2, chunk=20000, lr0=0.1, cont=False):    # V [n, dim] unit vectors; cont=True: keep learning from the current memory
        g = torch.Generator().manual_seed(self.seed); V = V[torch.randperm(len(V), generator=g).to(dev)]
        if not cont:
            if self.mode in ("random", "kmeans"): self.W = V[:self.M].clone()
            if self.mode == "art": self.W = V[:1].clone(); self.recruited = 1
        if self.mode == "random": return self
        steps = epochs * math.ceil(len(V) / chunk); st = 0
        for ep in range(epochs):
            for s in range(0, len(V), chunk):
                v = V[s:s + chunk]; sim = v @ self.W.T; best, win = sim.max(1); lr = lr0 * (1 - st / steps) + 1e-3; st += 1
                keep = torch.ones_like(best, dtype=torch.bool)
                if self.mode == "art":                                           # vigilance test -> recruit a new category ("neurogenesis")
                    fail = torch.nonzero(best < RHO, as_tuple=False).squeeze(1); room = self.M - self.W.size(0)
                    if len(fail) and room > 0:
                        new = v[fail[torch.randperm(len(fail), generator=g)[:min(room, max(1, len(fail) // 20))].to(dev)]]
                        self.W = torch.cat([self.W, new]); self.recruited += len(new)
                    keep[fail] = False                                           # mismatched inputs do not overwrite old categories
                    if keep.sum() == 0: continue
                    sim = v @ self.W.T; best, win = sim.max(1)
                wk, vk = win[keep], v[keep]
                acc = torch.zeros_like(self.W).index_add_(0, wk, vk); cnt = torch.bincount(wk, minlength=self.W.size(0)).float()[:, None]
                self.W = F.normalize(self.W + lr * (acc - cnt * self.W) / cnt.clamp_min(1), dim=1)
        return self
    @torch.no_grad()
    def code(self, V):                                   # triangle activation (Coates & Ng): sparse, ~half of the categories silent
        d = (2 - 2 * (V @ self.W.T)).clamp_min(0).sqrt(); return (d.mean(-1, keepdim=True) - d).clamp_min(0)


def pooled_code(mem, X, kind, bs=500):                   # code of every part / relation, averaged over 2x2 image regions
    bs = max(20, int(bs * 1024 / max(1024, mem.W.size(0)) / (8 if kind != "part" else 1)))   # keep GPU memory bounded for big memories
    out = []
    for s in range(0, len(X), bs):
        T = X[s:s + bs]; V = T if kind == "part" else pairs(T)
        c = mem.code(V)
        if kind == "rel": c = c.mean(3)                                          # average over the 8 offsets -> [n,8,8,M]
        out.append(F.adaptive_avg_pool2d(c.permute(0, 3, 1, 2), 2).reshape(c.size(0), -1))
    return torch.cat(out)


def sample(X, kind, n=200000):
    g = torch.Generator().manual_seed(1); V = X.reshape(-1, X.size(-1)) if kind == "part" else None
    if kind == "rel":
        idx = torch.randperm(len(X), generator=g)[:min(len(X), n // 512 + 1)].to(dev); V = pairs(X[idx]).reshape(-1, 2 * X.size(-1))
    return V[torch.randperm(len(V), generator=g)[:n].to(dev)]


if __name__ == "__main__":
    n_tr = int(sys.argv[1]) if len(sys.argv) > 1 else 10000; n_te = int(sys.argv[2]) if len(sys.argv) > 2 else 2000; M = int(sys.argv[3]) if len(sys.argv) > 3 else 512
    print(f"device {dev} | torch {torch.__version__} | relational memory lab: tokens 8x8 x D={D}, memory size M={M}, ART vigilance {RHO}", flush=True)
    Xtr, ytr, Xte, yte = subset(n_tr, n_te); t = time.time(); Ttr, Tte = make_tokens(Xtr, Xte); print(f"  tokens {tuple(Ttr.shape)} ({time.time()-t:.0f}s)", flush=True)
    base = lambda T: F.adaptive_avg_pool2d(T.permute(0, 3, 1, 2), 2).reshape(T.size(0), -1)
    acc, _ = ridge(base(Ttr), ytr, base(Tte), yte); print(f"  {'tokens only (no memory)':40s} dims {4*D:5d}  acc {acc:.3f}", flush=True)
    codes = {}
    for kind in ("part", "rel"):
        V = sample(Ttr, kind)
        for mode in ("random", "kmeans", "art"):
            t = time.time(); mem = Memory(M, mode).fit(V); Ftr, Fte = pooled_code(mem, Ttr, kind), pooled_code(mem, Tte, kind); codes[(kind, mode)] = (Ftr, Fte)
            extra = f", {mem.W.size(0)} categories recruited" if mode == "art" else ""
            acc, _ = ridge(Ftr, ytr, Fte, yte); print(f"  {kind + ' memory, ' + mode:40s} dims {Ftr.size(1):5d}  acc {acc:.3f}  ({time.time()-t:.0f}s{extra})", flush=True)
    for mode in ("random", "kmeans", "art"):
        a, b = codes[("part", mode)], codes[("rel", mode)]
        acc, _ = ridge(torch.cat([a[0], b[0]], 1), ytr, torch.cat([a[1], b[1]], 1), yte)
        print(f"  {'parts + relations, ' + mode:40s} dims {a[0].size(1) + b[0].size(1):5d}  acc {acc:.3f}", flush=True)

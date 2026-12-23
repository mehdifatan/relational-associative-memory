"""Four 2D ART layers (relational memory: parts + neighbour relations, ART + maturation + anti-Hebbian decorrelation 0.5)
stacked on the fixed Gabor front end, trained layer by layer without labels.

  --setting shrink : grids 16 -> 8 -> 4 -> 2 (2x2 average pooling between layers)
  --setting equal  : all four layers on the same 8 x 8 grid, no pooling (same layer size, as across visual cortex)
  --protos learned : ART + decorrelation          random : random directions (no learning), same structure

Each layer: tokens = its input channels at each location (z-scored, unit length); code = triangle activation of
300 part prototypes and 600 relation prototypes (a location paired with each of its 8 neighbours) -> 900 channels per location.
Read-out (ridge, labels only there), per layer: code alone, Gabor maps + code; and Gabor maps + all four layers.
Every code is average-pooled to 2 x 2 for the read-out (3600 dims per layer).

usage: python artstack.py --setting shrink|equal [--seed 0] [--n-train 50000]
needs gabor_items.py in the same folder.
"""
import math, time, argparse, csv, gc
import numpy as np, torch, torch.nn.functional as F
import gabor_items as G

dev = G.dev


class ARTLayer:
    def __init__(self, C, mp=300, mr=600, seed=0, learned=True, n_batches=782):
        self.C, self.mp, self.mr = C, mp, mr
        self.m = G.RelMem(C, mp=mp, mr=mr, rho=0.4, recruit=0.5, seed=seed, decor=(0.5 * 60 / n_batches) if learned else 0.0)
        self.learned = learned; self.seed = seed
    def set_stats(self, sample):                                   # channel mean / sd from training maps (no labels)
        T = sample.permute(0, 2, 3, 1).reshape(-1, self.C); self.m.mu, self.m.sd = T.mean(0), T.std(0) + 1e-6
        if not self.learned:
            g = torch.Generator().manual_seed(self.seed + 321)
            self.m.Wp[:] = F.normalize(torch.randn(self.mp, self.C, generator=g), dim=1).to(dev)
            self.m.Wr[:] = F.normalize(torch.randn(self.mr, 2 * self.C, generator=g), dim=1).to(dev); self.m.n = [self.mp, self.mr]
    def update(self, M):                                           # one ART + decorrelation step on a batch of maps
        T = self.m.tokens(M); P = self.m.pairs(T)
        self.m.art(T, self.m.Wp, self.m.wp, 0); self.m.art(P, self.m.Wr, self.m.wr, 1)
    @torch.no_grad()
    def code(self, M):
        """[B, C, G, G] -> [B, mp + mr, G, G]; same values as RelMem's code, but the relation part is computed from per-token
           projections (tokens are unit length, so a pair has length sqrt 2 and its cosine splits into two halves): much faster"""
        T = self.m.tokens(M); n0, n1 = self.m.n
        tri = lambda d: (d.mean(-1, keepdim=True) - d).clamp_min(0)
        Wp = self.m.Wp[:n0]; dp = (2 - 2 * (T @ Wp.t())).clamp_min(0).sqrt(); cp = F.pad(tri(dp), (0, self.mp - n0))
        Wr = self.m.Wr[:n1]; A = T @ Wr[:, :self.C].t(); B = T @ Wr[:, self.C:].t()                  # [B, G, G, n1]
        Gs = T.size(1); Bp = F.pad(B.permute(0, 3, 1, 2), (1, 1, 1, 1), mode="replicate").permute(0, 2, 3, 1)
        cr = 0
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if (dy, dx) == (0, 0): continue
                cos = (A + Bp[:, 1 + dy:1 + dy + Gs, 1 + dx:1 + dx + Gs]) / math.sqrt(2)
                cr = cr + tri((2 - 2 * cos).clamp_min(0).sqrt())
        cr = F.pad(cr / 8, (0, self.mr - n1))
        return torch.cat([cp, cr], -1).permute(0, 3, 1, 2)


def run_stack(setting, learned, Mtr, Mte, seed, bs=64):
    """train 4 layers one after the other (each on the frozen layers below it); return pooled 2x2 codes per layer"""
    n_batches = math.ceil(len(Mtr) / bs); pool = setting == "shrink"; layers = []
    perm = torch.randperm(len(Mtr), generator=torch.Generator().manual_seed(seed))
    def forward(M, upto):                                          # maps -> input of layer `upto`
        x = M.to(dev).float()
        for L in layers[:upto]:
            x = L.code(x)
            if pool: x = F.avg_pool2d(x, 2)
        return x
    for l in range(4):
        t = time.time(); C = 72 if l == 0 else 900
        L = ARTLayer(C, seed=seed + 10 * l, learned=learned, n_batches=n_batches); layers.append(L)
        with torch.no_grad():
            L.set_stats(torch.cat([forward(Mtr[perm[s:s + bs]], l) for s in range(0, 2000, bs)]))
            if learned:
                for s in range(0, len(Mtr), bs): L.update(forward(Mtr[perm[s:s + bs]], l))
        print(f"    layer {l+1}: input {C} ch, slots {L.m.n[0]}+{L.m.n[1]}  ({time.time()-t:.0f}s)", flush=True)
    feats = []
    with torch.no_grad():
        for M in (Mtr, Mte):
            out = [[] for _ in range(4)]
            for s in range(0, len(M), bs):
                x = M[s:s + bs].to(dev).float()
                for l, L in enumerate(layers):
                    x = L.code(x); out[l].append(F.adaptive_avg_pool2d(x, 2).reshape(len(x), -1).cpu())
                    if pool: x = F.avg_pool2d(x, 2)
            feats.append([torch.cat(o) for o in out])
    return feats                                                   # [train, test] x 4 layers, each [N, 3600]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--setting", choices=["shrink", "equal"], required=True)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--n-train", type=int, default=50000); ap.add_argument("--n-test", type=int, default=10000)
    ap.add_argument("--data-dir", default="./data"); a = ap.parse_args(); torch.manual_seed(a.seed); t0 = time.time()
    Xtr, ytr, Xte, yte, ncls = G.load_data("cifar10", a.data_dir, a.n_train, a.n_test, a.seed)
    g0 = 16 if a.setting == "shrink" else 8
    Mtr, Mte = G.gabor_maps(Xtr, g0).half(), G.gabor_maps(Xte, g0).half(); del Xtr, Xte; gc.collect()
    Btr, Bte = (F.adaptive_avg_pool2d(Mtr.float(), 8), F.adaptive_avg_pool2d(Mte.float(), 8)) if g0 != 8 else (Mtr.float(), Mte.float())
    print(f"{a.setting}: {len(ytr)} train / {len(yte)} test | Gabor input grid {g0} | device {dev} ({time.time()-t0:.0f}s)", flush=True)
    rows = []
    def report(label, ptr, pte):
        t = time.time(); acc, d = G.ridge(ptr, ytr, pte, yte, ncls); rows.append(dict(setting=a.setting, variant=label, test_acc=acc, dims=d))
        print(f"  {label:44s} {acc:.4f}   dims {d:6d}  ({time.time()-t:.0f}s)", flush=True)
        with open(f"artstack_{a.setting}_seed{a.seed}.partial.csv", "w", newline="") as f:     # saved after every result
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    report("Gabor maps 8x8 (base)", [Btr], [Bte])
    for learned in (True, False):
        tag = "learned" if learned else "random protos"; print(f"  -- {tag} stack", flush=True)
        (Ftr, Fte) = run_stack(a.setting, learned, Mtr, Mte, a.seed)
        for l in range(4):
            report(f"{tag}: layer {l+1} code alone", [Ftr[l]], [Fte[l]])
            report(f"{tag}: Gabor + layer {l+1}", [Btr, Ftr[l]], [Bte, Fte[l]])
        report(f"{tag}: Gabor + layers 1-2", [Btr, Ftr[0], Ftr[1]], [Bte, Fte[0], Fte[1]])   # all 4 layers (19008 dims) ran out of memory
        del Ftr, Fte; gc.collect(); torch.cuda.empty_cache() if dev.type == "cuda" else None
    Rtr, Rte = G.random_relu(Btr, Bte, 7200, a.seed + 90); report("control: Gabor + random ReLU (size of two layers)", [Btr, Rtr], [Bte, Rte]); del Rtr, Rte
    Rtr, Rte = G.random_relu(Btr, Bte, 3600, a.seed + 91); report("control: Gabor + random ReLU (size of one layer)", [Btr, Rtr], [Bte, Rte])
    import os; out = f"artstack_{a.setting}_seed{a.seed}.csv"; os.remove(f"artstack_{a.setting}_seed{a.seed}.partial.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"wrote {out}  (total {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()

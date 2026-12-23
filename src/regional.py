"""Shared vs regional ART: does each neuron need its own weights for its own receptive field?

Best structure: 6 Gabor frequency streams + coarse colour stream, 16 x 16 grid; per stream module 1 -> module 2 (cascade); every memory:
ART (vigilance 0.4, recruitment, maturation) + anti-Hebbian decorrelation 0.5 + learned anti-Hebbian lateral weights.
Read-out base = Gabor maps pooled 6 x 6 + coarse channels; ridge read-out (labels only there).

  shared     one set of prototypes used at every position (as so far; 50 parts + 100 relations per module)
  quadrants  each image quadrant has its own prototypes (4 regions x 50+100), learned only from inputs in that quadrant
  regions16  each of 16 regions (4 x 4 positions in module 1, 2 x 2 in module 2) has its own, smaller prototype set (12+25), so the total
             number of prototypes and the read-out size stay the same as 'shared' (16 x 37 = 592 vs 600 per module)
Regions see a one-position halo of their neighbours, so relations at region borders use the real neighbours.
The read-out pools each region separately (quadrants: 2 x 2 pooling; 16 regions: 4 x 4 pooling), giving the same number of features.

usage: python regional.py --seed 0 [--variants shared,quadrants,regions16]   (needs gabor_items.py, artstack.py, freqtest.py, lateral.py)
"""
import os, math, time, argparse, csv, gc
import numpy as np, torch, torch.nn.functional as F
import gabor_items as G
from artstack import ARTLayer
from freqtest import coarse_maps
from lateral import Lateral

dev = G.dev


class Regional:
    """nreg x nreg regions, each with its own ART layer and lateral weights; nreg = 1 is the shared memory"""
    def __init__(self, C, mp, mr, seed, n_batches, nreg):
        self.nreg, self.mp, self.mr = nreg, mp, mr
        self.layers = [ARTLayer(C, mp=mp, mr=mr, seed=seed + 1000 * r, n_batches=n_batches) for r in range(nreg * nreg)]
        self.lats = [Lateral(mp + mr) for _ in range(nreg * nreg)]
    def crops(self, x):
        """yields (region, crop with a one-position halo, inner slice of the crop, place in the full map); crops are square: the map is
           first padded by one position (replicate, as the relation code does at the image border)"""
        Gs = x.size(-1); s = Gs // self.nreg
        if self.nreg == 1:
            yield 0, x, (slice(None), slice(None)), (slice(None), slice(None)); return
        xp = F.pad(x, (1, 1, 1, 1), mode="replicate")
        for i in range(self.nreg):
            for j in range(self.nreg):
                yield (i * self.nreg + j, xp[..., i * s:i * s + s + 2, j * s:j * s + s + 2], (slice(1, s + 1), slice(1, s + 1)),
                       (slice(i * s, (i + 1) * s), slice(j * s, (j + 1) * s)))
    def set_stats(self, x):
        for r, c, _, _ in self.crops(x): self.layers[r].set_stats(c)
    def update(self, x):
        for r, c, _, _ in self.crops(x): self.layers[r].update(c)
    def code(self, x, lateral=True):
        Gs = x.size(-1); out = torch.zeros(len(x), self.mp + self.mr, Gs, Gs, device=dev)
        for r, c, (iy, ix), (py, px) in self.crops(x):
            k = self.layers[r].code(c)[..., iy, ix]; out[..., py, px] = self.lats[r].apply(k) if lateral else k
        return out
    def learn_lateral(self, x):
        for r, c, (iy, ix), _ in self.crops(x): self.lats[r].learn(self.layers[r].code(c)[..., iy, ix])


def run_stream(Mtr, Mte, idx, seed, nreg, mp, mr, bs=64, lat_frac=0.2):
    n_batches = math.ceil(len(Mtr) / bs); perm = torch.randperm(len(Mtr), generator=torch.Generator().manual_seed(seed))
    band = lambda M: M[:, idx].to(dev).float(); smp = range(0, min(2000, len(Mtr)), bs); nlat = range(0, int(lat_frac * len(Mtr)), bs)
    pool_out = max(2, nreg)                                       # one read-out cell per region (shared: quadrants)
    with torch.no_grad():
        R1 = Regional(len(idx), mp, mr, seed, n_batches, nreg); R1.set_stats(torch.cat([band(Mtr[perm[s:s + bs]]) for s in smp]))
        for s in range(0, len(Mtr), bs): R1.update(band(Mtr[perm[s:s + bs]]))
        for s in nlat: R1.learn_lateral(band(Mtr[perm[s:s + bs]]))
        inp2 = lambda x: torch.cat([F.avg_pool2d(R1.code(x), 2), F.avg_pool2d(x, 2)], 1)
        R2 = Regional(mp + mr + len(idx), mp, mr, seed + 1, n_batches, nreg); R2.set_stats(torch.cat([inp2(band(Mtr[perm[s:s + bs]])) for s in smp]))
        for s in range(0, len(Mtr), bs): R2.update(inp2(band(Mtr[perm[s:s + bs]])))
        for s in nlat: R2.learn_lateral(inp2(band(Mtr[perm[s:s + bs]])))
        out = []
        for M in (Mtr, Mte):
            f1, f2 = [], []
            for s in range(0, len(M), bs):
                x = band(M[s:s + bs]); c1 = R1.code(x); c2 = R2.code(torch.cat([F.avg_pool2d(c1, 2), F.avg_pool2d(x, 2)], 1))
                f1.append(F.adaptive_avg_pool2d(c1, pool_out).reshape(len(x), -1).cpu()); f2.append(F.adaptive_avg_pool2d(c2, pool_out).reshape(len(x), -1).cpu())
            out.append((torch.cat(f1).half(), torch.cat(f2).half()))
    return out


SETTINGS = {"shared": (1, 50, 100), "quadrants": (2, 50, 100), "regions16": (4, 12, 25)}
LABELS = {"shared": "shared prototypes (50+100)", "quadrants": "one prototype set per quadrant (4 x 50+100)",
          "regions16": "one prototype set per region (16 x 12+25)"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--n-train", type=int, default=50000)
    ap.add_argument("--n-test", type=int, default=10000); ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--variants", default="shared,quadrants,regions16"); ap.add_argument("--tag", default="")
    a = ap.parse_args(); torch.manual_seed(a.seed); t0 = time.time(); nf = 6
    Xtr, ytr, Xte, yte, ncls = G.load_data("cifar10", a.data_dir, a.n_train, a.n_test, a.seed)
    Mtr = G.gabor_maps(Xtr, 16, n_freqs=nf, fmin=0.04, fmax=0.45, dtype=torch.half); Mte = G.gabor_maps(Xte, 16, n_freqs=nf, fmin=0.04, fmax=0.45, dtype=torch.half)
    pool6 = lambda M: torch.cat([F.adaptive_avg_pool2d(M[s:s + 5000].float(), 6).reshape(len(M[s:s + 5000]), -1) for s in range(0, len(M), 5000)])
    Btr = torch.cat([pool6(Mtr), coarse_maps(Xtr, 6).reshape(len(Xtr), -1)], 1); Bte = torch.cat([pool6(Mte), coarse_maps(Xte, 6).reshape(len(Xte), -1)], 1)
    def coarse_stream(X):
        c = coarse_maps(X, 16)
        return torch.cat([c, F.avg_pool2d(c, 3, 1, 1, count_include_pad=False), F.avg_pool2d(c, 5, 1, 2, count_include_pad=False)], 1).half()
    Ctr, Cte = coarse_stream(Xtr), coarse_stream(Xte); del Xtr, Xte; gc.collect()
    streams = [(Mtr, Mte, torch.tensor([c * nf * 8 + f * 8 + o for c in range(3) for o in range(8)])) for f in range(nf)] + [(Ctr, Cte, torch.arange(Ctr.size(1)))]
    print(f"seed {a.seed}: 7 streams, variants {a.variants}, device {dev} ({time.time()-t0:.0f}s)", flush=True)
    rows = []
    def report(label, ptr, pte, note=""):
        t = time.time(); acc, d = G.ridge(ptr, ytr, pte, yte, ncls); rows.append(dict(variant=label, test_acc=acc, dims=d, note=note))
        print(f"  {label:56s} {acc:.4f}   dims {d:6d}  ({time.time()-t:.0f}s) {note}", flush=True)
        with open(f"regional{a.tag}_seed{a.seed}.partial.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    report("Gabor maps + coarse (base)", [Btr], [Bte]); k = None
    for v in a.variants.split(","):
        nreg, mp, mr = SETTINGS[v]; t = time.time(); m1tr, m1te, m2tr, m2te = [], [], [], []
        for si, (A, B, idx) in enumerate(streams):
            (a1, a2), (b1, b2) = run_stream(A, B, idx, a.seed + 100 * (si + 1), nreg, mp, mr)
            m1tr.append(a1); m2tr.append(a2); m1te.append(b1); m2te.append(b2)
            print(f"    {v}: stream {si+1}/7 done ({time.time()-t:.0f}s)", flush=True)
        P = [torch.cat(x, 1) for x in (m1tr, m2tr, m1te, m2te)]; k = P[0].size(1) + P[1].size(1)
        report(f"+ {LABELS[v]}", [Btr, P[0], P[1]], [Bte, P[2], P[3]], f"({time.time()-t:.0f}s)")
        del P, m1tr, m1te, m2tr, m2te; gc.collect()
    del Mtr, Mte, Ctr, Cte, streams; gc.collect()
    Rtr, Rte = G.random_relu(Btr[:, :, None, None], Bte[:, :, None, None], 8400, a.seed + 50)
    report("  control: + random ReLU (8400 features)", [Btr, Rtr.half()], [Bte, Rte.half()])
    out = f"regional{a.tag}_seed{a.seed}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    os.remove(f"regional{a.tag}_seed{a.seed}.partial.csv"); print(f"wrote {out}  (total {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()

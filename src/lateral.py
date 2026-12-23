"""Learned lateral (anti-Hebbian) weights between prototypes, and cascade connections between modules.

Front end: 6 Gabor frequency streams (0.04-0.45), 16 x 16 grid; read-out base = Gabor maps pooled 6 x 6 + 3 coarse colour channels.
A 7th stream gives the memories the coarse colour information too: the colour-opponent channels (L, R-G, B-Y) at 3 blur scales (9 channels),
with the same modules (so the random-ReLU control, which mixes the coarse channels, no longer has information the memories lack).
Per stream: module 1 (relational memory on the band) -> module 2 (memory on module-1 codes pooled 8 x 8), as in the best design.
All memories: ART (vigilance 0.4, recruitment, maturation) + anti-Hebbian weight decorrelation 0.5, 50+100 prototypes.

New:
  lateral weights  L >= 0 between the 150 prototypes of a module at each location (Foldiak-style). The response is
                   y = max(0, c - L y) (solved by iteration), c = the module's triangle code. L learns with an anti-Hebbian rule:
                   it grows between prototypes whose responses are positively correlated (dL = eta (corr - decay L)), diagonal 0,
                   each row's total inhibition capped at 1 (keeps the iteration stable). Learned after the module's prototypes.
  cascade          module 2 receives the module-1 code AND the stream's Gabor band (pooled 8 x 8), not only the module-1 code.
Variants: baseline | lateral | cascade | lateral + cascade. Module 1 (and its lateral weights) are shared across variants.

usage: python lateral.py [--seed 0]      (needs gabor_items.py, artstack.py, freqtest.py in the same folder)
"""
import os, math, time, argparse, csv, gc
import numpy as np, torch, torch.nn.functional as F
import gabor_items as G
from artstack import ARTLayer
from freqtest import coarse_maps

dev = G.dev


class Lateral:
    """anti-Hebbian lateral inhibition among K channels at each location"""
    def __init__(self, K, eta=0.05, decay=0.1, steps=12):
        self.L = torch.zeros(K, K, device=dev); self.s = None; self.eta, self.decay, self.steps = eta, decay, steps
    def apply(self, c):                                            # c: [B, K, H, W] -> inhibited response
        if self.s is None: return c
        y = c
        for _ in range(self.steps):                                # damped iteration toward y = max(0, c - L y)
            inh = torch.einsum("bjhw,ij->bihw", y / self.s[None, :, None, None], self.L) * self.s[None, :, None, None]
            y = 0.5 * y + 0.5 * (c - inh).clamp_min(0)
        return y
    def learn(self, c):
        if self.s is None: self.s = c.transpose(0, 1).reshape(c.size(1), -1).std(1) + 1e-6
        y = self.apply(c); z = (y / self.s[None, :, None, None]).transpose(0, 1).reshape(y.size(1), -1)
        z = z - z.mean(1, keepdim=True); zs = z / (z.norm(dim=1, keepdim=True) + 1e-6); corr = zs @ zs.t()
        L = self.L + self.eta * (corr.clamp_min(0) - self.decay * self.L); L.fill_diagonal_(0); L = L.clamp_min(0)
        L = L / L.sum(1, keepdim=True).clamp_min(1.0)               # each row's total inhibition <= 1
        self.L = L
    def summary(self):
        return float(self.L.sum(1).mean()), float((self.L > 0.01).float().mean())


def run_stream(Mtr, Mte, idx, seed, bs=64, lat_frac=0.2):
    n_batches = math.ceil(len(Mtr) / bs); perm = torch.randperm(len(Mtr), generator=torch.Generator().manual_seed(seed))
    band = lambda M: M[:, idx].to(dev).float(); smp = range(0, min(2000, len(Mtr)), bs); nlat = range(0, int(lat_frac * len(Mtr)), bs)
    with torch.no_grad():
        L1 = ARTLayer(len(idx), mp=50, mr=100, seed=seed, n_batches=n_batches)
        L1.set_stats(torch.cat([band(Mtr[perm[s:s + bs]]) for s in smp]))
        for s in range(0, len(Mtr), bs): L1.update(band(Mtr[perm[s:s + bs]]))
        lat1 = Lateral(150)
        for s in nlat: lat1.learn(L1.code(band(Mtr[perm[s:s + bs]])))
        info = {"lat1": lat1.summary()}
        def inp2(x, variant):                                      # input of module 2
            c = L1.code(x); c = lat1.apply(c) if variant.startswith("lateral") else c
            parts = [F.avg_pool2d(c, 2)]
            if variant.endswith("cascade"): parts.append(F.avg_pool2d(x, 2))
            return torch.cat(parts, 1)
        mods = {}
        for v in ["baseline", "lateral", "cascade", "lateral_cascade"]:
            C2 = 150 + (len(idx) if v.endswith("cascade") else 0)
            L2 = ARTLayer(C2, mp=50, mr=100, seed=seed + 1, n_batches=n_batches)
            L2.set_stats(torch.cat([inp2(band(Mtr[perm[s:s + bs]]), v) for s in smp]))
            for s in range(0, len(Mtr), bs): L2.update(inp2(band(Mtr[perm[s:s + bs]]), v))
            lat2 = None
            if v.startswith("lateral"):
                lat2 = Lateral(150)
                for s in nlat: lat2.learn(L2.code(inp2(band(Mtr[perm[s:s + bs]]), v)))
                info[f"lat2_{v}"] = lat2.summary()
            mods[v] = (L2, lat2)
        out = []
        for M in (Mtr, Mte):
            f = {k: [] for k in ["m1", "m1_lat"] + [f"m2_{v}" for v in mods]}
            for s in range(0, len(M), bs):
                x = band(M[s:s + bs]); c1 = L1.code(x); y1 = lat1.apply(c1)
                p = lambda t: F.adaptive_avg_pool2d(t, 2).reshape(len(x), -1).cpu()
                f["m1"].append(p(c1)); f["m1_lat"].append(p(y1))
                for v, (L2, lat2) in mods.items():
                    c2 = L2.code(inp2(x, v)); f[f"m2_{v}"].append(p(lat2.apply(c2) if lat2 is not None else c2))
            out.append({k: torch.cat(vv).half() for k, vv in f.items()})
    return out, info


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--n-train", type=int, default=50000)
    ap.add_argument("--n-test", type=int, default=10000); ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--no-coarse-stream", dest="coarse_stream", action="store_false", help="leave out the 7th (coarse colour) stream")
    a = ap.parse_args()
    torch.manual_seed(a.seed); t0 = time.time(); nf = 6
    Xtr, ytr, Xte, yte, ncls = G.load_data("cifar10", a.data_dir, a.n_train, a.n_test, a.seed)
    Mtr = G.gabor_maps(Xtr, 16, n_freqs=nf, fmin=0.04, fmax=0.45, dtype=torch.half); Mte = G.gabor_maps(Xte, 16, n_freqs=nf, fmin=0.04, fmax=0.45, dtype=torch.half)
    pool6 = lambda M: torch.cat([F.adaptive_avg_pool2d(M[s:s + 5000].float(), 6).reshape(len(M[s:s + 5000]), -1) for s in range(0, len(M), 5000)])
    Btr = torch.cat([pool6(Mtr), coarse_maps(Xtr, 6).reshape(len(Xtr), -1)], 1); Bte = torch.cat([pool6(Mte), coarse_maps(Xte, 6).reshape(len(Xte), -1)], 1)
    def coarse_stream(X):                                          # 7th stream: colour-opponent channels at 3 blur scales, 16 x 16
        c = coarse_maps(X, 16)
        return torch.cat([c, F.avg_pool2d(c, 3, 1, 1, count_include_pad=False), F.avg_pool2d(c, 5, 1, 2, count_include_pad=False)], 1).half()
    Ctr, Cte = (coarse_stream(Xtr), coarse_stream(Xte)) if a.coarse_stream else (None, None)
    del Xtr, Xte; gc.collect()
    print(f"seed {a.seed}: Gabor maps {tuple(Mtr.shape[1:])} + coarse in the read-out{' + coarse colour stream' if a.coarse_stream else ''}, device {dev} ({time.time()-t0:.0f}s)", flush=True)
    rows = []
    def report(label, ptr, pte, note=""):
        t = time.time(); acc, d = G.ridge(ptr, ytr, pte, yte, ncls); rows.append(dict(variant=label, test_acc=acc, dims=d, note=note))
        print(f"  {label:46s} {acc:.4f}   dims {d:6d}  ({time.time()-t:.0f}s) {note}", flush=True)
        with open(f"lateral_seed{a.seed}.partial.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    report("Gabor maps + coarse (base)", [Btr], [Bte])
    feats = [{}, {}]; infos = []
    for fi in range(nf):
        t = time.time(); idx = torch.tensor([c * nf * 8 + fi * 8 + o for c in range(3) for o in range(8)])
        out, info = run_stream(Mtr, Mte, idx, a.seed + 100 * (fi + 1)); infos.append(info)
        for j in (0, 1):
            for k, v in out[j].items(): feats[j].setdefault(k, []).append(v)
        print(f"    stream {fi+1}/{nf} done ({time.time()-t:.0f}s)  lateral module 1: mean row sum {info['lat1'][0]:.2f}, "
              f"connections > 0.01: {info['lat1'][1]:.2f}", flush=True)
    if a.coarse_stream:
        t = time.time(); out, info = run_stream(Ctr, Cte, torch.arange(Ctr.size(1)), a.seed + 900)
        for j in (0, 1):
            for k, v in out[j].items(): feats[j].setdefault(k, []).append(v)
        print(f"    stream 7 (coarse colour, {Ctr.size(1)} channels) done ({time.time()-t:.0f}s)  lateral module 1: mean row sum {info['lat1'][0]:.2f}", flush=True)
    del Mtr, Mte, Ctr, Cte; gc.collect()                           # free the maps before the read-outs (host memory)
    Ftr = {k: torch.cat(v, 1) for k, v in feats[0].items()}; Fte = {k: torch.cat(v, 1) for k, v in feats[1].items()}
    del feats; gc.collect()
    report("+ module 1", [Btr, Ftr["m1"]], [Bte, Fte["m1"]])
    report("+ module 1 with lateral weights", [Btr, Ftr["m1_lat"]], [Bte, Fte["m1_lat"]])
    m1 = {"baseline": "m1", "cascade": "m1", "lateral": "m1_lat", "lateral_cascade": "m1_lat"}
    names = {"baseline": "two modules (baseline)", "lateral": "two modules, lateral weights", "cascade": "two modules, cascade",
             "lateral_cascade": "two modules, lateral weights + cascade"}
    for v in ["baseline", "lateral", "cascade", "lateral_cascade"]:
        report(f"+ {names[v]}", [Btr, Ftr[m1[v]], Ftr[f"m2_{v}"]], [Bte, Fte[m1[v]], Fte[f"m2_{v}"]])
    k = Ftr["m1"].size(1) + Ftr["m2_baseline"].size(1)
    Rtr, Rte = G.random_relu(Btr[:, :, None, None], Bte[:, :, None, None], k, a.seed + 50)
    report("  control: + random ReLU (size of two modules)", [Btr, Rtr.half()], [Bte, Rte.half()])
    out = f"lateral_seed{a.seed}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    os.remove(f"lateral_seed{a.seed}.partial.csv"); print(f"wrote {out}  (total {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()

"""Best model, scaled and extended.

Best model so far (0.746): 6 Gabor frequency streams (0.04-0.45) + a coarse colour stream (L, R-G, B-Y at 3 blur scales), 16 x 16 grid;
per stream module 1 -> module 2 (cascade: module 2 also gets the stream's input, pooled 8 x 8); every memory: ART (vigilance 0.4,
recruitment, maturation) + anti-Hebbian weight decorrelation 0.5 + learned anti-Hebbian lateral weights; read-out base = Gabor maps pooled
6 x 6 + 3 coarse channels; ridge read-out (labels only there).

Variants (all against same-size random ReLU controls):
  best         the model above, 50 parts + 100 relations per module
  best_cross   best + learned lateral weights BETWEEN streams: one anti-Hebbian lateral matrix over the module-1 codes of all 7 streams
               at each read-out position (7 x 150 units), so units of different frequency bands can inhibit each other
  big          the model above with twice the prototypes: 100 + 200 per module
  topo_lat     topographic ART (prototypes on 2D sheets, neighbourhood learning; decorrelation only between distant prototypes)
               + learned lateral weights + cascade, 50 + 100

usage: python best.py --seed 0 [--variants best,big,topo]    (needs gabor_items.py, artstack.py, freqtest.py, lateral.py, topo.py)
"""
import os, math, time, argparse, csv, gc
import numpy as np, torch, torch.nn.functional as F
import gabor_items as G
from artstack import ARTLayer
from freqtest import coarse_maps
from lateral import Lateral
from topo import TopoMem
from art3 import ART3Mem
from art3h import ResetMem, module1_update, module2_mismatch
import topox

dev = G.dev


def layer(C, mp, mr, seed, n_batches, topo, art3=False, tx=None):
    if tx is not None: return topox.make_layer(C, mp, mr, seed, n_batches, **tx)      # topographic + RBF / soft learning / ART-3
    L = ARTLayer(C, mp=mp, mr=mr, seed=seed, n_batches=n_batches)
    if topo: L.m = TopoMem(C, mp=mp, mr=mr, rho=0.4, recruit=0.5, seed=seed, decor=L.m.decor, n_batches=n_batches)
    if art3: L.m = ART3Mem(C, mp=mp, mr=mr, rho=0.4, recruit=0.5, seed=seed, decor=L.m.decor, fatigue=True, search=3)   # ART-3: fatigue + search
    return L


def run_stream(Mtr, Mte, idx, seed, mp, mr, topo=False, bs=64, lat_frac=0.2, art3=None, tx=None):
    """trains module 1 (+ lateral) and module 2 (cascade, + lateral); returns pooled 2 x 2 codes of both modules.
       art3 = "fatigue": ART-3 transmitter fatigue + search in both modules (learned one after the other, as in the best model)
       art3 = "reset"  : ART-3 hierarchical reset: module 1 warms up on 10 % of the images, its lateral weights are learned, then both modules
                         learn in the same pass and where module 2 fails vigilance the module-1 categories that won there are reset
                         (transmitter depleted, search for another category); the lateral weights are re-learned afterwards"""
    n_batches = math.ceil(len(Mtr) / bs); perm = torch.randperm(len(Mtr), generator=torch.Generator().manual_seed(seed))
    band = lambda M: M[:, idx].to(dev).float(); smp = range(0, min(2000, len(Mtr)), bs); nlat = range(0, int(lat_frac * len(Mtr)), bs)
    batches = list(range(0, len(Mtr), bs))
    with torch.no_grad():
        L1 = layer(len(idx), mp, mr, seed, n_batches, topo, art3 == "fatigue", tx)
        if art3 == "reset": L1.m = ResetMem(len(idx), mp=mp, mr=mr, rho=0.4, recruit=0.5, seed=seed, decor=L1.m.decor)
        L1.set_stats(torch.cat([band(Mtr[perm[s:s + bs]]) for s in smp]))
        upd1 = (lambda x, mis=None: module1_update(L1, x, mis)) if art3 == "reset" else (lambda x, mis=None: L1.update(x))
        first = batches[:max(1, len(batches) // 10)] if art3 == "reset" else batches
        for s in first: upd1(band(Mtr[perm[s:s + bs]]))
        lat1 = Lateral(mp + mr)
        for s in nlat: lat1.learn(L1.code(band(Mtr[perm[s:s + bs]])))
        inp2 = lambda x: torch.cat([F.avg_pool2d(lat1.apply(L1.code(x)), 2), F.avg_pool2d(x, 2)], 1)
        L2 = layer(mp + mr + len(idx), mp, mr, seed + 1, n_batches, topo, art3 == "fatigue", tx); L2.set_stats(torch.cat([inp2(band(Mtr[perm[s:s + bs]])) for s in smp]))
        if art3 == "reset":
            for s in batches[len(first):] + first:
                x = band(Mtr[perm[s:s + bs]]); x2 = inp2(x); mis = module2_mismatch(L2, x2); L2.update(x2); upd1(x, mis)
            lat1 = Lateral(mp + mr)                                # re-learned for the final module-1 prototypes
            for s in nlat: lat1.learn(L1.code(band(Mtr[perm[s:s + bs]])))
        else:
            for s in batches: L2.update(inp2(band(Mtr[perm[s:s + bs]])))
        lat2 = Lateral(mp + mr)
        for s in nlat: lat2.learn(L2.code(inp2(band(Mtr[perm[s:s + bs]]))))
        out = []
        for M in (Mtr, Mte):
            f1, f2 = [], []
            for s in range(0, len(M), bs):
                x = band(M[s:s + bs]); y1 = lat1.apply(L1.code(x))
                c2 = lat2.apply(L2.code(torch.cat([F.avg_pool2d(y1, 2), F.avg_pool2d(x, 2)], 1)))
                f1.append(F.adaptive_avg_pool2d(y1, 2).cpu()); f2.append(F.adaptive_avg_pool2d(c2, 2).cpu())
            out.append((torch.cat(f1).half(), torch.cat(f2).half()))            # [N, mp+mr, 2, 2] each
    return out


TX = {"topo_rbf": dict(rbf=True), "topo_rbf_grad": dict(rbf=True, soft=True), "topo_art3": dict(fatigue=True, search=3),
      "topo_rbf_art3": dict(rbf=True, fatigue=True, search=3)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--n-train", type=int, default=50000)
    ap.add_argument("--n-test", type=int, default=10000); ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--variants", default="best,big,topo", help="comma list of: best (also gives best_cross), big, topo, art3, art3h, topo_rbf, topo_rbf_grad, topo_art3, topo_rbf_art3")
    ap.add_argument("--tag", default="", help="extra text in the output file name (to run variant groups in separate processes)")
    a = ap.parse_args(); torch.manual_seed(a.seed); t0 = time.time(); nf = 6; todo = a.variants.split(",")
    Xtr, ytr, Xte, yte, ncls = G.load_data("cifar10", a.data_dir, a.n_train, a.n_test, a.seed)
    Mtr = G.gabor_maps(Xtr, 16, n_freqs=nf, fmin=0.04, fmax=0.45, dtype=torch.half); Mte = G.gabor_maps(Xte, 16, n_freqs=nf, fmin=0.04, fmax=0.45, dtype=torch.half)
    pool6 = lambda M: torch.cat([F.adaptive_avg_pool2d(M[s:s + 5000].float(), 6).reshape(len(M[s:s + 5000]), -1) for s in range(0, len(M), 5000)])
    Btr = torch.cat([pool6(Mtr), coarse_maps(Xtr, 6).reshape(len(Xtr), -1)], 1); Bte = torch.cat([pool6(Mte), coarse_maps(Xte, 6).reshape(len(Xte), -1)], 1)
    def coarse_stream(X):
        c = coarse_maps(X, 16)
        return torch.cat([c, F.avg_pool2d(c, 3, 1, 1, count_include_pad=False), F.avg_pool2d(c, 5, 1, 2, count_include_pad=False)], 1).half()
    Ctr, Cte = coarse_stream(Xtr), coarse_stream(Xte); del Xtr, Xte; gc.collect()
    streams = [(Mtr, Mte, torch.tensor([c * nf * 8 + f * 8 + o for c in range(3) for o in range(8)])) for f in range(nf)] + [(Ctr, Cte, torch.arange(Ctr.size(1)))]
    print(f"seed {a.seed}: 7 streams, variants {todo}, device {dev} ({time.time()-t0:.0f}s)", flush=True)
    rows = []
    def report(label, ptr, pte, note=""):
        t = time.time(); acc, d = G.ridge(ptr, ytr, pte, yte, ncls); rows.append(dict(variant=label, test_acc=acc, dims=d, note=note))
        print(f"  {label:50s} {acc:.4f}   dims {d:6d}  ({time.time()-t:.0f}s) {note}", flush=True)
        with open(f"best{a.tag}_seed{a.seed}.partial.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    report("Gabor maps + coarse (base)", [Btr], [Bte])
    flat = lambda t: t.reshape(len(t), -1)
    sizes = {}
    for v, (mp, mr, topo) in [("best", (50, 100, False)), ("big", (100, 200, False)), ("topo", (50, 100, True)),
                              ("art3", (50, 100, False)), ("art3h", (50, 100, False))] + [(k, (50, 100, True)) for k in TX]:
        if v not in todo: continue
        t = time.time(); m1tr, m1te, m2tr, m2te = [], [], [], []
        for si, (A, B, idx) in enumerate(streams):
            (a1, a2), (b1, b2) = run_stream(A, B, idx, a.seed + 100 * (si + 1), mp, mr, topo,
                                            art3={"art3": "fatigue", "art3h": "reset"}.get(v), tx=TX.get(v))
            m1tr.append(a1); m2tr.append(a2); m1te.append(b1); m2te.append(b2)
            print(f"    {v}: stream {si+1}/7 done ({time.time()-t:.0f}s)", flush=True)
        label = {"best": "best model (50+100 per module)", "big": "best model, 100+200 per module",
                 "topo": "topographic + lateral weights + cascade (50+100)",
                 "art3": "ART-3 fatigue + search + lateral + cascade (50+100)", "art3h": "ART-3 hierarchical reset + lateral + cascade (50+100)",
                 "topo_rbf": "topographic + RBF units + lateral + cascade", "topo_rbf_grad": "topographic + RBF + soft gradient learning + lateral + cascade",
                 "topo_art3": "topographic + ART-3 fatigue + search + lateral + cascade", "topo_rbf_art3": "topographic + RBF + ART-3 + lateral + cascade"}[v]
        M2tr, M2te = flat(torch.cat(m2tr, 1)), flat(torch.cat(m2te, 1))
        report(f"+ {label}", [Btr, flat(torch.cat(m1tr, 1)), M2tr], [Bte, flat(torch.cat(m1te, 1)), M2te], f"({time.time()-t:.0f}s)")
        sizes[v] = M2tr.size(1) * 2
        if v == "best":                                            # lateral weights between streams, on the module-1 codes
            t = time.time(); X1tr, X1te = torch.cat(m1tr, 1), torch.cat(m1te, 1)                # [N, 7*150, 2, 2]
            cross = Lateral(X1tr.size(1))
            for s in range(0, len(X1tr) // 5, 256): cross.learn(X1tr[s:s + 256].to(dev).float())
            ap_ = lambda X: torch.cat([cross.apply(X[s:s + 1024].to(dev).float()).cpu() for s in range(0, len(X), 1024)]).half()
            report("+ best model + lateral weights between streams", [Btr, flat(ap_(X1tr)), M2tr], [Bte, flat(ap_(X1te)), M2te],
                   f"between-stream inhibition: mean row sum {cross.summary()[0]:.2f} ({time.time()-t:.0f}s)")
            del X1tr, X1te
        del m1tr, m1te, m2tr, m2te, M2tr, M2te; gc.collect()
    del Mtr, Mte, Ctr, Cte, streams; gc.collect()
    for k in sorted(set(sizes.values())):
        Rtr, Rte = G.random_relu(Btr[:, :, None, None], Bte[:, :, None, None], k, a.seed + 50 + k)
        report(f"  control: + random ReLU ({k} features)", [Btr, Rtr.half()], [Bte, Rte.half()]); del Rtr, Rte; gc.collect()
    out = f"best{a.tag}_seed{a.seed}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    os.remove(f"best{a.tag}_seed{a.seed}.partial.csv"); print(f"wrote {out}  (total {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()

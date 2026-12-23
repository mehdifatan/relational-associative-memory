"""Two or three serial modules per frequency stream: (Gabor -> relational memory) -> (Gabor -> relational memory) [-> (Gabor -> memory)].
--modules 3: a third module repeats PCA -> Gabor (0.30 cycles/position) -> memory on the module-2 code map (8 x 8).

6 Gabor frequencies (0.04-0.45), each its own stream on a 16 x 16 grid (24 channels: 3 colour x 8 orientations).
Module 1 per stream: relational memory (parts + neighbour relations; ART + maturation + anti-Hebbian decorrelation 0.5; 50+100 prototypes).
Module 2 per stream, two versions:
  serial memory   : the module-1 code map, pooled to 8 x 8, goes straight into a second relational memory (as in the 4-layer stack)
  Gabor -> memory : the module-1 code map is reduced to 24 channels (PCA, no labels), filtered by a second Gabor stage
                    (8 orientations, 0.15 cycles/position, energy = "filter-rectify-filter" / second-order processing),
                    pooled to 8 x 8, then a second relational memory
Read-out (ridge, labels only there): Gabor maps pooled to 6 x 6 + module codes (each pooled to 2 x 2), against same-size random ReLU.

usage: python serial.py [--seed 0] [--n-train 50000]      (needs gabor_items.py and artstack.py in the same folder)
"""
import os, math, time, argparse, csv, gc
import numpy as np, torch, torch.nn.functional as F
import gabor_items as G
from artstack import ARTLayer

dev = G.dev


def second_gabor(n_oris=8, f=0.15):
    R, I = G.gabor_bank(1, n_oris, f, f); return R[0].to(dev), I[0].to(dev)       # [8, 1, k, k]


def run_stream(Mtr, Mte, idx, seed, bs=64, modules=2):
    """Mtr/Mte: [N, 144, 16, 16] half. Returns pooled codes (train, test) for module 1, serial module 2 and Gabor module 2."""
    n_batches = math.ceil(len(Mtr) / bs); perm = torch.randperm(len(Mtr), generator=torch.Generator().manual_seed(seed))
    band = lambda M: M[:, idx].to(dev).float()
    L1 = ARTLayer(len(idx), mp=50, mr=100, seed=seed, n_batches=n_batches)
    with torch.no_grad():
        L1.set_stats(torch.cat([band(Mtr[perm[s:s + bs]]) for s in range(0, min(2000, len(Mtr)), bs)]))
        for s in range(0, len(Mtr), bs): L1.update(band(Mtr[perm[s:s + bs]]))
        # PCA of module-1 code channels (fitted on training images, no labels) for the second Gabor stage
        C1 = torch.cat([L1.code(band(Mtr[perm[s:s + bs]])) for s in range(0, min(2000, len(Mtr)), bs)])            # [2000, 150, 16, 16]
        T = C1.permute(0, 2, 3, 1).reshape(-1, C1.size(1)); mu = T.mean(0); ev, V = G._eigh(((T - mu).t() @ (T - mu)) / len(T))
        P = V[:, -24:]; Rg, Ig = second_gabor(); k = Rg.size(-1); del C1, T
    def stage2_inputs(x):
        c1 = L1.code(x)                                                                             # [B, 150, 16, 16]
        a = F.avg_pool2d(c1, 2)                                                                     # serial input, 8 x 8
        z = torch.einsum("bchw,cd->bdhw", c1 - mu[None, :, None, None], P)                          # 24 PCA channels
        zp = F.pad(z, (k // 2,) * 4, mode="reflect").reshape(-1, 1, 16 + 2 * (k // 2), 16 + 2 * (k // 2))
        e = torch.sqrt(F.conv2d(zp, Rg) ** 2 + F.conv2d(zp, Ig) ** 2 + 1e-8).reshape(len(x), -1, 16, 16)   # [B, 24*8, 16, 16]
        return c1, a, F.avg_pool2d(e, 2)
    L2a = ARTLayer(150, mp=50, mr=100, seed=seed + 1, n_batches=n_batches)
    L2b = ARTLayer(192, mp=50, mr=100, seed=seed + 2, n_batches=n_batches)
    with torch.no_grad():
        smp = [stage2_inputs(band(Mtr[perm[s:s + bs]])) for s in range(0, min(2000, len(Mtr)), bs)]
        L2a.set_stats(torch.cat([x[1] for x in smp])); L2b.set_stats(torch.cat([x[2] for x in smp])); del smp
        for s in range(0, len(Mtr), bs):
            _, a, b = stage2_inputs(band(Mtr[perm[s:s + bs]])); L2a.update(a); L2b.update(b)
    if modules >= 3:                                               # module 3: (PCA -> Gabor -> memory) on the module-2 code map (8 x 8)
        with torch.no_grad():
            C2 = torch.cat([L2b.code(stage2_inputs(band(Mtr[perm[s:s + bs]]))[2]) for s in range(0, min(2000, len(Mtr)), bs)])
            T = C2.permute(0, 2, 3, 1).reshape(-1, C2.size(1)); mu3 = T.mean(0); _, V3 = G._eigh(((T - mu3).t() @ (T - mu3)) / len(T))
            P3 = V3[:, -24:]; R3, I3 = second_gabor(f=0.30); k3 = R3.size(-1); del C2, T
        def stage3_input(b):
            c2 = L2b.code(b); z = torch.einsum("bchw,cd->bdhw", c2 - mu3[None, :, None, None], P3)
            zp = F.pad(z, (k3 // 2,) * 4, mode="reflect").reshape(-1, 1, 8 + 2 * (k3 // 2), 8 + 2 * (k3 // 2))
            return c2, torch.sqrt(F.conv2d(zp, R3) ** 2 + F.conv2d(zp, I3) ** 2 + 1e-8).reshape(len(b), -1, 8, 8)   # [B, 192, 8, 8]
        L3 = ARTLayer(192, mp=50, mr=100, seed=seed + 3, n_batches=n_batches)
        with torch.no_grad():
            L3.set_stats(torch.cat([stage3_input(stage2_inputs(band(Mtr[perm[s:s + bs]]))[2])[1] for s in range(0, min(2000, len(Mtr)), bs)]))
            for s in range(0, len(Mtr), bs): L3.update(stage3_input(stage2_inputs(band(Mtr[perm[s:s + bs]]))[2])[1])
    with torch.no_grad():
        out = []
        for M in (Mtr, Mte):
            f1, f2a, f2b, f3 = [], [], [], []
            for s in range(0, len(M), bs):
                c1, a, b = stage2_inputs(band(M[s:s + bs]))
                f1.append(F.adaptive_avg_pool2d(c1, 2).reshape(len(c1), -1).cpu())
                f2a.append(F.adaptive_avg_pool2d(L2a.code(a), 2).reshape(len(c1), -1).cpu())
                if modules >= 3:
                    c2, e3 = stage3_input(b); f2b.append(F.adaptive_avg_pool2d(c2, 2).reshape(len(c1), -1).cpu())
                    f3.append(F.adaptive_avg_pool2d(L3.code(e3), 2).reshape(len(c1), -1).cpu())
                else:
                    f2b.append(F.adaptive_avg_pool2d(L2b.code(b), 2).reshape(len(c1), -1).cpu())
            h = lambda L: torch.cat(L).half()                    # stored as half (host memory); the read-out computes in float32
            out.append((h(f1), h(f2a), h(f2b), h(f3) if f3 else None))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--n-train", type=int, default=50000)
    ap.add_argument("--modules", type=int, default=2, choices=[2, 3])
    ap.add_argument("--n-test", type=int, default=10000); ap.add_argument("--data-dir", default="./data"); a = ap.parse_args()
    torch.manual_seed(a.seed); t0 = time.time(); nf = 6
    tag = "" if a.modules == 2 else "3"                               # output name: serial_seedN.csv or serial3_seedN.csv
    Xtr, ytr, Xte, yte, ncls = G.load_data("cifar10", a.data_dir, a.n_train, a.n_test, a.seed)
    Mtr = G.gabor_maps(Xtr, 16, n_freqs=nf, fmin=0.04, fmax=0.45, dtype=torch.half); Mte = G.gabor_maps(Xte, 16, n_freqs=nf, fmin=0.04, fmax=0.45, dtype=torch.half)
    del Xtr, Xte; gc.collect()
    pool6 = lambda M: torch.cat([F.adaptive_avg_pool2d(M[s:s + 5000].float(), 6).reshape(len(M[s:s + 5000]), -1) for s in range(0, len(M), 5000)])
    Btr, Bte = pool6(Mtr), pool6(Mte)                                 # float32 (random ReLU controls are computed from these)
    print(f"seed {a.seed}: Gabor maps {tuple(Mtr.shape[1:])}, read-out base {Btr.size(1)} dims, device {dev} ({time.time()-t0:.0f}s)", flush=True)
    rows = []
    def report(label, ptr, pte):
        t = time.time(); acc, d = G.ridge(ptr, ytr, pte, yte, ncls); rows.append(dict(variant=label, test_acc=acc, dims=d))
        print(f"  {label:52s} {acc:.4f}   dims {d:6d}  ({time.time()-t:.0f}s)", flush=True)
        with open(f"serial{tag}_seed{a.seed}.partial.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    report("Gabor maps, 6 freq, pooled 6x6 (base)", [Btr], [Bte])
    m1, m2a, m2b, m3 = [[], []], [[], []], [[], []], [[], []]
    for f in range(nf):
        t = time.time(); idx = torch.tensor([c * nf * 8 + f * 8 + o for c in range(3) for o in range(8)])
        (tr, te) = run_stream(Mtr, Mte, idx, a.seed + 100 * (f + 1), modules=a.modules)
        for lst, i in ((m1, 0), (m2a, 1), (m2b, 2), (m3, 3)):
            if tr[i] is not None: lst[0].append(tr[i]); lst[1].append(te[i])
        print(f"    stream {f+1}/{nf} done ({time.time()-t:.0f}s)", flush=True)
    m1, m2a, m2b = [[torch.cat(x, 1) for x in m] for m in (m1, m2a, m2b)]
    m3 = [torch.cat(x, 1) for x in m3] if m3[0] else None
    report("+ module 1 per stream (Gabor -> memory)", [Btr, m1[0]], [Bte, m1[1]])
    report("+ module 1 + serial memory per stream", [Btr, m1[0], m2a[0]], [Bte, m1[1], m2a[1]])
    report("+ module 1 + (Gabor -> memory) per stream", [Btr, m1[0], m2b[0]], [Bte, m1[1], m2b[1]])
    report("module 2 alone: (Gabor -> memory) codes", [m2b[0]], [m2b[1]])
    report("module 2 alone: serial memory codes", [m2a[0]], [m2a[1]])
    if m3 is not None:
        report("+ module 1 + (Gabor -> memory) x 2 per stream", [Btr, m1[0], m2b[0], m3[0]], [Bte, m1[1], m2b[1], m3[1]])
        report("module 3 alone: (Gabor -> memory) codes", [m3[0]], [m3[1]])
    sizes = [(m1[0].size(1), "one module"), (m1[0].size(1) + m2b[0].size(1), "two modules")]
    if m3 is not None: sizes.append((m1[0].size(1) + m2b[0].size(1) + m3[0].size(1), "three modules"))
    for k, lab in sizes:
        Rtr, Rte = G.random_relu(Btr.reshape(len(Btr), -1, 6, 6), Bte.reshape(len(Bte), -1, 6, 6), k, a.seed + 50 + k)
        Rtr, Rte = Rtr.half(), Rte.half(); report(f"  control: + random ReLU (size of {lab})", [Btr, Rtr], [Bte, Rte]); del Rtr, Rte
    out = f"serial{tag}_seed{a.seed}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    os.remove(f"serial{tag}_seed{a.seed}.partial.csv"); print(f"wrote {out}  (total {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()

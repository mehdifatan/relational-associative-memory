"""Topographic ART: prototypes placed on a 2D sheet, SOM-like neighbourhood learning, Mexican-hat lateral interaction.

Front end and model as in the latest design: 6 Gabor frequency streams (0.04-0.45) + a 7th stream on the coarse colour-opponent channels
(3 blur scales), 16 x 16 grid; per stream module 1 -> module 2 (module 2 on the module-1 code pooled 8 x 8); read-out base = Gabor maps
pooled 6 x 6 + 3 coarse channels. All memories: ART (vigilance 0.4, recruitment, maturation) + anti-Hebbian decorrelation 0.5.

Topography: the 50 part prototypes sit on a 5 x 10 sheet and the 100 relation prototypes on a 10 x 10 sheet.
  neighbourhood learning : the inputs a prototype wins also pull its sheet neighbours, weighted by a Gaussian of sheet distance whose
                           width shrinks from 2.0 to 0.5 over training (Kohonen); at width 0 this is the usual ART update
  decorrelation          : kept, but only between prototypes farther apart on the sheet than twice the current width, so neighbours may be similar
  Mexican hat            : on the code, each prototype's response gets excitation from near neighbours and inhibition from farther ones on its sheet
                           (difference of Gaussians, widths 1 and 3; inhibition per unit at most 0.5 of its input)
Variants: baseline | topographic | topographic + Mexican hat. Also printed: how much more similar sheet neighbours are than distant prototypes.

usage: python topo.py [--seed 0]      (needs gabor_items.py, artstack.py, freqtest.py in the same folder)
"""
import os, math, time, argparse, csv, gc
import numpy as np, torch, torch.nn.functional as F
import gabor_items as G
from artstack import ARTLayer
from freqtest import coarse_maps

dev = G.dev


def sheet(n, rows):
    cols = n // rows; yx = torch.stack(torch.meshgrid(torch.arange(rows), torch.arange(cols)), -1).reshape(-1, 2).float()
    return torch.cdist(yx, yx).to(dev)                              # [n, n] sheet distances


class TopoMem(G.RelMem):
    def __init__(self, *a, n_batches=782, s0=2.0, s1=0.5, **kw):
        super().__init__(*a, **kw); self.D = [sheet(len(self.Wp), 5), sheet(len(self.Wr), 10)]
        self.step = 0; self.total = 2 * n_batches; self.s0, self.s1 = s0, s1
    def width(self):
        t = min(1.0, self.step / max(1, self.total)); return self.s0 * (self.s1 / self.s0) ** t
    def art(self, V, W, wins, k):
        self.step += 1; sig = self.width()
        V = V.reshape(-1, V.size(-1)); V = V[torch.randperm(len(V), generator=self.g)[:self.ns].to(dev)]; n = self.n[k]
        if n == 0: W[0] = V[0]; n = 1
        best, win = (V @ W[:n].t()).max(1); fail = torch.nonzero(best < self.rho).squeeze(1); room = len(W) - n
        if fail.numel() and room > 0:
            pick = fail[torch.randperm(fail.numel(), generator=self.g)[:min(room, max(1, int(fail.numel() * self.recruit)))].to(dev)]
            W[n:n + len(pick)] = V[pick]; n += len(pick); best, win = (V @ W[:n].t()).max(1)
        keep = best >= self.rho; v, w = V[keep], win[keep]
        acc = torch.zeros_like(W[:n]).index_add_(0, w, v); cnt = torch.bincount(w, minlength=n).float()
        H = torch.exp(-self.D[k][:n, :n] ** 2 / (2 * sig ** 2))     # neighbourhood on the sheet
        accH, cntH = H @ acc, H @ cnt
        rate = (self.lr / (1 + wins[:n] / self.tau)) * (cntH > 1e-3).float()
        W[:n] = F.normalize(W[:n] + rate[:, None] * (accH / cntH.clamp_min(1e-6)[:, None] - W[:n]), dim=1)
        wins[:n] += cnt; self.n[k] = n
        if self.decor > 0 and n > 1:                                 # decorrelation only between prototypes far apart on the sheet
            Wn = W[:n]; Gm = (Wn @ Wn.t()) * (self.D[k][:n, :n] > 2 * sig).float()
            W[:n] = F.normalize(Wn - (self.decor / n) * (Gm @ Wn), dim=1)
    def topo_contrast(self):
        out = []
        for k, W in ((0, self.Wp), (1, self.Wr)):
            n = self.n[k]; C = W[:n] @ W[:n].t(); D = self.D[k][:n, :n]
            near, far = C[(D > 0) & (D <= 1.01)].mean(), C[D >= 3].mean(); out.append(float(near - far))
        return out


def mexican_hat(n, rows, se=1.0, si=3.0, a=0.3, b=0.5):
    D = sheet(n, rows); K = a * torch.exp(-D ** 2 / (2 * se ** 2)) - b * torch.exp(-D ** 2 / (2 * si ** 2)); K.fill_diagonal_(0)
    neg = (-K).clamp_min(0); K = torch.where(K < 0, K * (0.5 / neg.sum(1, keepdim=True).clamp_min(0.5)), K)   # total inhibition <= 0.5
    return K


class Hat:
    def __init__(self, mp=50, mr=100):
        self.Kp, self.Kr, self.mp = mexican_hat(mp, 5), mexican_hat(mr, 10), mp; self.s = None
    def apply(self, c):                                              # c: [B, mp+mr, H, W]
        if self.s is None: self.s = c.transpose(0, 1).reshape(c.size(1), -1).std(1).clamp_min(1e-6)
        z = c / self.s[None, :, None, None]; p, r = z[:, :self.mp], z[:, self.mp:]
        p = p + torch.einsum("bjhw,ij->bihw", p, self.Kp); r = r + torch.einsum("bjhw,ij->bihw", r, self.Kr)
        return (torch.cat([p, r], 1) * self.s[None, :, None, None]).clamp_min(0)


def make(C, variant, seed, n_batches):
    L = ARTLayer(C, mp=50, mr=100, seed=seed, n_batches=n_batches)
    if variant != "baseline":
        L.m = TopoMem(C, mp=50, mr=100, rho=0.4, recruit=0.5, seed=seed, decor=L.m.decor, n_batches=n_batches)
    return L


def run_stream(Mtr, Mte, idx, seed, variant, bs=64):
    n_batches = math.ceil(len(Mtr) / bs); perm = torch.randperm(len(Mtr), generator=torch.Generator().manual_seed(seed))
    band = lambda M: M[:, idx].to(dev).float(); smp = range(0, min(2000, len(Mtr)), bs)
    with torch.no_grad():
        L1 = make(len(idx), variant, seed, n_batches); L1.set_stats(torch.cat([band(Mtr[perm[s:s + bs]]) for s in smp]))
        for s in range(0, len(Mtr), bs): L1.update(band(Mtr[perm[s:s + bs]]))
        hat1 = Hat() if variant == "topo_hat" else None
        c1f = (lambda x: hat1.apply(L1.code(x))) if hat1 else L1.code
        if hat1: hat1.apply(torch.cat([L1.code(band(Mtr[perm[s:s + bs]])) for s in smp]))     # fixes the scale from training codes
        L2 = make(150, variant, seed + 1, n_batches)
        L2.set_stats(torch.cat([F.avg_pool2d(c1f(band(Mtr[perm[s:s + bs]])), 2) for s in smp]))
        for s in range(0, len(Mtr), bs): L2.update(F.avg_pool2d(c1f(band(Mtr[perm[s:s + bs]])), 2))
        hat2 = Hat() if variant == "topo_hat" else None
        if hat2: hat2.apply(torch.cat([L2.code(F.avg_pool2d(c1f(band(Mtr[perm[s:s + bs]])), 2)) for s in smp]))
        info = L1.m.topo_contrast() if hasattr(L1.m, "topo_contrast") else [float("nan")] * 2
        out = []
        for M in (Mtr, Mte):
            f1, f2 = [], []
            for s in range(0, len(M), bs):
                x = band(M[s:s + bs]); c1 = c1f(x); c2 = L2.code(F.avg_pool2d(c1, 2)); c2 = hat2.apply(c2) if hat2 else c2
                f1.append(F.adaptive_avg_pool2d(c1, 2).reshape(len(x), -1).cpu()); f2.append(F.adaptive_avg_pool2d(c2, 2).reshape(len(x), -1).cpu())
            out.append((torch.cat(f1).half(), torch.cat(f2).half()))
    return out, info


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--n-train", type=int, default=50000)
    ap.add_argument("--n-test", type=int, default=10000); ap.add_argument("--data-dir", default="./data"); a = ap.parse_args()
    torch.manual_seed(a.seed); t0 = time.time(); nf = 6
    Xtr, ytr, Xte, yte, ncls = G.load_data("cifar10", a.data_dir, a.n_train, a.n_test, a.seed)
    Mtr = G.gabor_maps(Xtr, 16, n_freqs=nf, fmin=0.04, fmax=0.45, dtype=torch.half); Mte = G.gabor_maps(Xte, 16, n_freqs=nf, fmin=0.04, fmax=0.45, dtype=torch.half)
    pool6 = lambda M: torch.cat([F.adaptive_avg_pool2d(M[s:s + 5000].float(), 6).reshape(len(M[s:s + 5000]), -1) for s in range(0, len(M), 5000)])
    Btr = torch.cat([pool6(Mtr), coarse_maps(Xtr, 6).reshape(len(Xtr), -1)], 1); Bte = torch.cat([pool6(Mte), coarse_maps(Xte, 6).reshape(len(Xte), -1)], 1)
    def coarse_stream(X):
        c = coarse_maps(X, 16)
        return torch.cat([c, F.avg_pool2d(c, 3, 1, 1, count_include_pad=False), F.avg_pool2d(c, 5, 1, 2, count_include_pad=False)], 1).half()
    Ctr, Cte = coarse_stream(Xtr), coarse_stream(Xte); del Xtr, Xte; gc.collect()
    print(f"seed {a.seed}: 6 Gabor streams + coarse colour stream, device {dev} ({time.time()-t0:.0f}s)", flush=True)
    streams = [(Mtr, Mte, torch.tensor([c * nf * 8 + f * 8 + o for c in range(3) for o in range(8)])) for f in range(nf)] + [(Ctr, Cte, torch.arange(Ctr.size(1)))]
    rows = []
    def report(label, ptr, pte, note=""):
        t = time.time(); acc, d = G.ridge(ptr, ytr, pte, yte, ncls); rows.append(dict(variant=label, test_acc=acc, dims=d, note=note))
        print(f"  {label:44s} {acc:.4f}   dims {d:6d}  ({time.time()-t:.0f}s) {note}", flush=True)
        with open(f"topo_seed{a.seed}.partial.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    report("Gabor maps + coarse (base)", [Btr], [Bte])
    names = {"baseline": "two modules (baseline)", "topo": "two modules, topographic", "topo_hat": "two modules, topographic + Mexican hat"}
    feats = {}
    for v in ["baseline", "topo", "topo_hat"]:
        t = time.time(); f1tr, f1te, f2tr, f2te, tc = [], [], [], [], []
        for si, (A, B, idx) in enumerate(streams):
            ((a1, a2), (b1, b2)), info = run_stream(A, B, idx, a.seed + 100 * (si + 1), v)
            f1tr.append(a1); f2tr.append(a2); f1te.append(b1); f2te.append(b2); tc.append(info)
        P = [torch.cat(x, 1) for x in (f1tr, f2tr, f1te, f2te)]; tc = np.array(tc); tc = tc.mean(0) if np.isfinite(tc).all() else [np.nan, np.nan]
        note = f"({time.time()-t:.0f}s)" + ("" if v == "baseline" else f" neighbour minus distant similarity, module 1: parts {tc[0]:+.3f}, relations {tc[1]:+.3f}")
        report(f"+ module 1 only ({names[v]})", [Btr, P[0]], [Bte, P[2]])
        report(f"+ {names[v]}", [Btr, P[0], P[1]], [Bte, P[2], P[3]], note); k = P[0].size(1) + P[1].size(1)
        del P, f1tr, f1te, f2tr, f2te; gc.collect()
    del Mtr, Mte, Ctr, Cte; gc.collect()
    Rtr, Rte = G.random_relu(Btr[:, :, None, None], Bte[:, :, None, None], k, a.seed + 50)
    report("  control: + random ReLU (size of two modules)", [Btr, Rtr.half()], [Bte, Rte.half()])
    out = f"topo_seed{a.seed}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    os.remove(f"topo_seed{a.seed}.partial.csv"); print(f"wrote {out}  (total {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()

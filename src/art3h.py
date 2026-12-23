"""Hierarchical ART-3: two modules per frequency stream that learn together, with top-down reset.

Per stream (6 Gabor frequencies, 0.04-0.45, 16 x 16 grid; best design so far = module 1 + serial memory):
  module 1: relational memory on the stream's 24 Gabor channels (parts + neighbour relations, 50+100 prototypes)
  module 2: relational memory on the module-1 code map pooled to 8 x 8 (50+100 prototypes)
  all memories: ART (vigilance 0.4, recruitment, maturation) + anti-Hebbian decorrelation 0.5

Variants (same sizes):
  sequential : module 1 learns on all images, then module 2 (as in serial.py)
  joint      : both learn in the same pass (module 2 starts after a 10 % warm-up of module 1), no feedback
  ART-3 reset: joint + hierarchical reset. Where module 2 cannot match its input (its best part prototype fails vigilance),
               the module-1 categories that won in that 2 x 2 region are reset, as in ART 3 (Carpenter & Grossberg, 1990):
               their transmitter is depleted and the inputs there search for another category (the next candidates that pass
               vigilance); depleted transmitters recover over time.
Read-out: ridge on Gabor maps (pooled 6 x 6) + module-1 + module-2 codes; same-size random ReLU control.

usage: python art3h.py [--seed 0]      (needs gabor_items.py, artstack.py, art3.py in the same folder)
"""
import os, math, time, argparse, csv, gc
import numpy as np, torch, torch.nn.functional as F
import gabor_items as G
from artstack import ARTLayer
from art3 import ART3Mem

dev = G.dev


class ResetMem(ART3Mem):
    """ART memory whose update takes, for each input, a flag 'reset': the input's first choice is excluded (its transmitter is
       depleted) and it searches the next candidates. Without flags it is exactly the current ART rule (fatigue off, one candidate)."""
    def __init__(self, *a, deplete_reset=0.2, **kw):
        super().__init__(*a, fatigue=False, search=3, **kw); self.dr = deplete_reset; self.n_reset = 0; self.n_seen = 0
    def update_flagged(self, V, flags, W, wins, k):
        n = self.n[k]
        if n == 0: W[0] = V[0]; n = 1
        def choose(n):
            s = V @ W[:n].t(); se = s * self.z[k][:n]
            top = se.argmax(1)
            se = torch.where(flags[:, None] & (torch.arange(n, device=dev)[None] == top[:, None]), torch.full_like(se, -9.0), se)
            cand = se.topk(min(3, n), 1).indices; ok = s.gather(1, cand) >= self.rho
            ok = torch.where(flags[:, None], ok, ok & (torch.arange(ok.size(1), device=dev)[None] == 0))   # no reset: first choice only
            return cand.gather(1, ok.float().argmax(1)[:, None])[:, 0], ok.any(1), top
        win, passed, top = choose(n); fail = torch.nonzero(~passed).squeeze(1); room = len(W) - n
        if fail.numel() and room > 0:
            pick = fail[torch.randperm(fail.numel(), generator=self.g)[:min(room, max(1, int(fail.numel() * self.recruit)))].to(dev)]
            W[n:n + len(pick)] = V[pick]; n += len(pick); win, passed, top = choose(n)
        v, w = V[passed], win[passed]
        acc = torch.zeros_like(W[:n]).index_add_(0, w, v); cnt = torch.bincount(w, minlength=n).float()
        W[:n] = F.normalize(W[:n] + ((self.lr / (1 + wins[:n] / self.tau)) * (cnt > 0).float())[:, None] * (acc / cnt.clamp_min(1)[:, None] - W[:n]), dim=1)
        wins[:n] += cnt; self.n[k] = n
        # transmitter: depleted at categories that were reset, recovers toward 1
        if flags.any():
            r = torch.bincount(top[flags], minlength=n).float(); z = self.z[k][:n]
            self.z[k][:n] = (z + self.rec * (1 - z) - self.dr * r / r.sum().clamp_min(1) * min(n, 50)).clamp(0.05, 1.0)
        else:
            self.z[k][:n] = self.z[k][:n] + self.rec * (1 - self.z[k][:n])
        self.n_reset += int(flags.sum()); self.n_seen += len(flags)
        if self.decor > 0 and n > 1:
            Wn = W[:n]; Gm = Wn @ Wn.t() - torch.eye(n, device=Wn.device); W[:n] = F.normalize(Wn - (self.decor / n) * (Gm @ Wn), dim=1)


def module1_update(L1, x, mismatch, ns=2048):
    """one module-1 step: sample tokens and neighbour pairs; flag those inside regions where module 2 mismatched"""
    m = L1.m; T = m.tokens(x); B, Gs = T.size(0), T.size(1)
    flag_map = F.interpolate(mismatch[:, None].float(), size=(Gs, Gs), mode="nearest")[:, 0].bool() if mismatch is not None \
        else torch.zeros(B, Gs, Gs, dtype=torch.bool, device=dev)
    Tv, Tf = T.reshape(-1, T.size(-1)), flag_map.reshape(-1)
    i = torch.randperm(len(Tv), generator=m.g)[:ns].to(dev); m.update_flagged(Tv[i], Tf[i], m.Wp, m.wp, 0)
    P = m.pairs(T); Pv = P.reshape(-1, P.size(-1)); Pf = flag_map[:, :, :, None].expand(-1, -1, -1, 8).reshape(-1)
    i = torch.randperm(len(Pv), generator=m.g)[:ns].to(dev); m.update_flagged(Pv[i], Pf[i], m.Wr, m.wr, 1)


def module2_mismatch(L2, x2):
    """locations where module 2's best part prototype fails vigilance"""
    m = L2.m; T = m.tokens(x2); n = m.n[0]
    if n == 0: return torch.ones(T.shape[:3], dtype=torch.bool, device=dev)
    return (T @ m.Wp[:n].t()).max(-1).values < m.rho


def run_stream(Mtr, Mte, idx, seed, variant, bs=64):
    n_batches = math.ceil(len(Mtr) / bs); perm = torch.randperm(len(Mtr), generator=torch.Generator().manual_seed(seed))
    band = lambda M: M[:, idx].to(dev).float()
    L1 = ARTLayer(len(idx), mp=50, mr=100, seed=seed, n_batches=n_batches)
    L1.m = ResetMem(len(idx), mp=50, mr=100, rho=0.4, recruit=0.5, seed=seed, decor=L1.m.decor)
    L2 = ARTLayer(150, mp=50, mr=100, seed=seed + 1, n_batches=n_batches)
    up = lambda x: F.avg_pool2d(L1.code(x), 2)
    with torch.no_grad():
        L1.set_stats(torch.cat([band(Mtr[perm[s:s + bs]]) for s in range(0, min(2000, len(Mtr)), bs)]))
        batches = list(range(0, len(Mtr), bs)); warm = max(1, len(batches) // 10)
        if variant == "sequential":
            for s in batches: module1_update(L1, band(Mtr[perm[s:s + bs]]), None)
            L2.set_stats(torch.cat([up(band(Mtr[perm[s:s + bs]])) for s in range(0, min(2000, len(Mtr)), bs)]))
            for s in batches: L2.update(up(band(Mtr[perm[s:s + bs]])))
        else:
            for s in batches[:warm]: module1_update(L1, band(Mtr[perm[s:s + bs]]), None)
            L2.set_stats(torch.cat([up(band(Mtr[perm[s:s + bs]])) for s in range(0, min(2000, len(Mtr)), bs)]))
            for s in batches[warm:] + batches[:warm]:              # one full pass for module 2; module 1 sees the warm-up batches twice
                x = band(Mtr[perm[s:s + bs]]); x2 = up(x)
                mis = module2_mismatch(L2, x2) if variant == "art3_reset" else None
                L2.update(x2); module1_update(L1, x, mis)
        reset_share = L1.m.n_reset / max(1, L1.m.n_seen)
        out = []
        for M in (Mtr, Mte):
            f1, f2 = [], []
            for s in range(0, len(M), bs):
                x = band(M[s:s + bs]); c1 = L1.code(x)
                f1.append(F.adaptive_avg_pool2d(c1, 2).reshape(len(x), -1).cpu())
                f2.append(F.adaptive_avg_pool2d(L2.code(F.avg_pool2d(c1, 2)), 2).reshape(len(x), -1).cpu())
            out.append((torch.cat(f1).half(), torch.cat(f2).half()))
    return out, reset_share


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--n-train", type=int, default=50000)
    ap.add_argument("--n-test", type=int, default=10000); ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--fset", default="current", choices=["current", "proper"], help="Gabor bands: current 0.04-0.45 or proper 0.10-0.40")
    ap.add_argument("--coarse", action="store_true", help="add the 3 coarse colour-opponent channels to the read-out base")
    a = ap.parse_args(); fmin, fmax = (0.04, 0.45) if a.fset == "current" else (0.10, 0.40)
    torch.manual_seed(a.seed); t0 = time.time(); nf = 6
    Xtr, ytr, Xte, yte, ncls = G.load_data("cifar10", a.data_dir, a.n_train, a.n_test, a.seed)
    Mtr = G.gabor_maps(Xtr, 16, n_freqs=nf, fmin=fmin, fmax=fmax, dtype=torch.half); Mte = G.gabor_maps(Xte, 16, n_freqs=nf, fmin=fmin, fmax=fmax, dtype=torch.half)
    pool6 = lambda M: torch.cat([F.adaptive_avg_pool2d(M[s:s + 5000].float(), 6).reshape(len(M[s:s + 5000]), -1) for s in range(0, len(M), 5000)])
    Btr, Bte = pool6(Mtr), pool6(Mte)
    if a.coarse:
        from freqtest import coarse_maps
        Btr = torch.cat([Btr, coarse_maps(Xtr, 6).reshape(len(Xtr), -1)], 1); Bte = torch.cat([Bte, coarse_maps(Xte, 6).reshape(len(Xte), -1)], 1)
    del Xtr, Xte; gc.collect()
    print(f"seed {a.seed}: Gabor maps {tuple(Mtr.shape[1:])}, device {dev} ({time.time()-t0:.0f}s)", flush=True)
    rows = []
    def report(label, ptr, pte, note=""):
        t = time.time(); acc, d = G.ridge(ptr, ytr, pte, yte, ncls); rows.append(dict(variant=label, test_acc=acc, dims=d, note=note))
        print(f"  {label:50s} {acc:.4f}   dims {d:6d}  ({time.time()-t:.0f}s) {note}", flush=True)
        with open(f"art3h_seed{a.seed}.partial.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    report(f"Gabor maps, 6 freq ({a.fset}{' + coarse' if a.coarse else ''}), pooled 6x6 (base)", [Btr], [Bte])
    names = {"sequential": "two modules, learned one after the other", "joint": "two modules, learned together",
             "art3_reset": "two modules, together + ART-3 hierarchical reset"}
    k = None
    for variant in ["sequential", "joint", "art3_reset"]:
        t = time.time(); f1tr, f1te, f2tr, f2te, rs = [], [], [], [], []
        for f in range(nf):
            idx = torch.tensor([c * nf * 8 + f * 8 + o for c in range(3) for o in range(8)])
            ((a1, a2), (b1, b2)), r = run_stream(Mtr, Mte, idx, a.seed + 100 * (f + 1), variant)
            f1tr.append(a1); f2tr.append(a2); f1te.append(b1); f2te.append(b2); rs.append(r)
        P1tr, P1te, P2tr, P2te = torch.cat(f1tr, 1), torch.cat(f1te, 1), torch.cat(f2tr, 1), torch.cat(f2te, 1)
        note = f"module-1 inputs reset {np.mean(rs):.3f} ({time.time()-t:.0f}s)"
        report(f"+ module 1 only ({names[variant]})", [Btr, P1tr], [Bte, P1te])
        report(f"+ {names[variant]}", [Btr, P1tr, P2tr], [Bte, P1te, P2te], note); k = P1tr.size(1) + P2tr.size(1)
        del P1tr, P1te, P2tr, P2te, f1tr, f1te, f2tr, f2te; gc.collect()
    Rtr, Rte = G.random_relu(Btr[:, :, None, None], Bte[:, :, None, None], k, a.seed + 50)
    report("  control: + random ReLU (size of two modules)", [Btr, Rtr.half()], [Bte, Rte.half()])
    out = f"art3h_seed{a.seed}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    os.remove(f"art3h_seed{a.seed}.partial.csv"); print(f"wrote {out}  (total {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()

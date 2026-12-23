"""ART-3-style search with transmitter fatigue in the stream memories (module 1), against the current ART memory.

Carpenter & Grossberg (1990), ART 3: when the chosen category fails the vigilance test, the transmitter at its active synapses is
depleted, so the input settles on another category; transmitters recover over time. Here, per memory (parts and relations):
  * every prototype has a transmitter level z in [0.05, 1]; the CHOICE uses similarity x z, the VIGILANCE test uses the raw similarity
  * fatigue: after each batch z drops in proportion to how often the prototype won (relative to the average) and recovers toward 1
  * search: candidates are tried in order of (similarity x z), top 3; the first that passes vigilance learns; if none, recruit / skip
With cosine similarity for both choice and match, search without fatigue changes nothing (the best match is also the best choice),
so the variants are: current ART | fatigue only (no search) | fatigue + search (ART-3 style) | ART-3 style without decorrelation.
The transmitter acts only during learning; codes are computed as before.

6 Gabor frequency streams (0.04-0.45), 16 x 16 grid, one memory per stream (50 parts + 100 relations).
Read-out: ridge on Gabor maps (pooled 6 x 6) + module codes; same-size random ReLU control.

usage: python art3.py [--seed 0]      (needs gabor_items.py and artstack.py in the same folder)
"""
import os, math, time, argparse, csv, gc
import numpy as np, torch, torch.nn.functional as F
import gabor_items as G
from artstack import ARTLayer

dev = G.dev


class ART3Mem(G.RelMem):
    def __init__(self, *args, fatigue=True, search=3, deplete=0.03, recover=0.1, **kw):
        super().__init__(*args, **kw); self.fatigue, self.search, self.dep, self.rec = fatigue, search, deplete, recover
        self.z = [torch.ones(len(self.Wp), device=dev), torch.ones(len(self.Wr), device=dev)]
    def choose(self, V, W, n, k):
        s = V @ W[:n].t(); se = s * self.z[k][:n] if self.fatigue else s
        cand = se.topk(min(self.search, n), 1).indices                       # candidates in order of choice strength
        ok = s.gather(1, cand) >= self.rho                                   # vigilance on the raw match
        first = ok.float().argmax(1); passed = ok.any(1)
        return cand.gather(1, first[:, None])[:, 0], passed, s
    def art(self, V, W, wins, k):
        V = V.reshape(-1, V.size(-1)); V = V[torch.randperm(len(V), generator=self.g)[:self.ns].to(dev)]; n = self.n[k]
        if n == 0: W[0] = V[0]; n = 1
        win, passed, _ = self.choose(V, W, n, k); fail = torch.nonzero(~passed).squeeze(1); room = len(W) - n
        if fail.numel() and room > 0:
            pick = fail[torch.randperm(fail.numel(), generator=self.g)[:min(room, max(1, int(fail.numel() * self.recruit)))].to(dev)]
            W[n:n + len(pick)] = V[pick]; n += len(pick); win, passed, _ = self.choose(V, W, n, k)
        v, w = V[passed], win[passed]
        acc = torch.zeros_like(W[:n]).index_add_(0, w, v); cnt = torch.bincount(w, minlength=n).float()
        W[:n] = F.normalize(W[:n] + ((self.lr / (1 + wins[:n] / self.tau)) * (cnt > 0).float())[:, None] * (acc / cnt.clamp_min(1)[:, None] - W[:n]), dim=1)
        wins[:n] += cnt; self.n[k] = n
        if self.fatigue:                                                     # transmitter depletion by use, recovery toward 1
            use = cnt / cnt.mean().clamp_min(1e-6); z = self.z[k][:n]
            self.z[k][:n] = (z + self.rec * (1 - z) - self.dep * use).clamp(0.05, 1.0)
        if self.decor > 0 and n > 1:
            Wn = W[:n]; Gm = Wn @ Wn.t() - torch.eye(n, device=Wn.device); W[:n] = F.normalize(Wn - (self.decor / n) * (Gm @ Wn), dim=1)
        self.stats = (float(passed.float().mean()), float(self.z[k][:n].min()) if self.fatigue else 1.0)


def make_layer(C, variant, seed, n_batches):
    L = ARTLayer(C, mp=50, mr=100, seed=seed, n_batches=n_batches)
    decor = 0.0 if variant == "art3_nodecor" else L.m.decor          # current ART = ART3Mem without fatigue, one candidate (same rule)
    L.m = ART3Mem(C, mp=50, mr=100, rho=0.4, recruit=0.5, seed=seed, decor=decor,
                  fatigue=(variant != "art"), search=(3 if variant.startswith("art3") else 1))
    return L


def run_stream(Mtr, Mte, idx, seed, variant, bs=64):
    n_batches = math.ceil(len(Mtr) / bs); perm = torch.randperm(len(Mtr), generator=torch.Generator().manual_seed(seed))
    band = lambda M: M[:, idx].to(dev).float(); L = make_layer(len(idx), variant, seed, n_batches); passed = []
    with torch.no_grad():
        L.set_stats(torch.cat([band(Mtr[perm[s:s + bs]]) for s in range(0, min(2000, len(Mtr)), bs)]))
        for s in range(0, len(Mtr), bs):
            L.update(band(Mtr[perm[s:s + bs]]))
            if hasattr(L.m, "stats"): passed.append(L.m.stats[0])
        out = [torch.cat([F.adaptive_avg_pool2d(L.code(band(M[s:s + bs])), 2).reshape(len(M[s:s + bs]), -1).cpu() for s in range(0, len(M), bs)]).half()
               for M in (Mtr, Mte)]
    return out, (np.mean(passed[-100:]) if passed else float("nan"))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--n-train", type=int, default=50000)
    ap.add_argument("--n-test", type=int, default=10000); ap.add_argument("--data-dir", default="./data"); a = ap.parse_args()
    torch.manual_seed(a.seed); t0 = time.time(); nf = 6
    Xtr, ytr, Xte, yte, ncls = G.load_data("cifar10", a.data_dir, a.n_train, a.n_test, a.seed)
    Mtr = G.gabor_maps(Xtr, 16, n_freqs=nf, fmin=0.04, fmax=0.45, dtype=torch.half); Mte = G.gabor_maps(Xte, 16, n_freqs=nf, fmin=0.04, fmax=0.45, dtype=torch.half)
    del Xtr, Xte; gc.collect()
    pool6 = lambda M: torch.cat([F.adaptive_avg_pool2d(M[s:s + 5000].float(), 6).reshape(len(M[s:s + 5000]), -1) for s in range(0, len(M), 5000)])
    Btr, Bte = pool6(Mtr), pool6(Mte)
    print(f"seed {a.seed}: Gabor maps {tuple(Mtr.shape[1:])}, device {dev} ({time.time()-t0:.0f}s)", flush=True)
    rows = []
    def report(label, ptr, pte, extra=""):
        t = time.time(); acc, d = G.ridge(ptr, ytr, pte, yte, ncls); rows.append(dict(variant=label, test_acc=acc, dims=d, note=extra))
        print(f"  {label:44s} {acc:.4f}   dims {d:6d}  ({time.time()-t:.0f}s) {extra}", flush=True)
        with open(f"art3_seed{a.seed}.partial.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    report("Gabor maps, 6 freq, pooled 6x6 (base)", [Btr], [Bte])
    names = {"art": "+ module 1: current ART", "fatigue": "+ module 1: ART + transmitter fatigue",
             "art3": "+ module 1: ART-3 style (fatigue + search)", "art3_nodecor": "+ module 1: ART-3 style, no decorrelation"}
    k = None
    for variant in ["art", "fatigue", "art3", "art3_nodecor"]:
        t = time.time(); ftr, fte, pas = [], [], []
        for f in range(nf):
            idx = torch.tensor([c * nf * 8 + f * 8 + o for c in range(3) for o in range(8)])
            (tr, te), p = run_stream(Mtr, Mte, idx, a.seed + 100 * (f + 1), variant); ftr.append(tr); fte.append(te); pas.append(p)
        Ftr, Fte = torch.cat(ftr, 1), torch.cat(fte, 1); k = Ftr.size(1)
        report(names[variant], [Btr, Ftr], [Bte, Fte], f"inputs passing vigilance {np.nanmean(pas):.2f} ({time.time()-t:.0f}s)")
        del Ftr, Fte, ftr, fte; gc.collect()
    Rtr, Rte = G.random_relu(Btr.reshape(len(Btr), -1, 6, 6), Bte.reshape(len(Bte), -1, 6, 6), k, a.seed + 50)
    report("  control: + random ReLU (same size)", [Btr, Rtr.half()], [Bte, Rte.half()])
    out = f"art3_seed{a.seed}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    os.remove(f"art3_seed{a.seed}.partial.csv"); print(f"wrote {out}  (total {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()

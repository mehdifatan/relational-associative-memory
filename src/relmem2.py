"""Three follow-up tests of the relational memory lab (labels only in the ridge read-out).

  confirm   : parts / relations / both x random / k-means / ART, larger data (default 20000/5000), several seeds -> mean and spread
  vigilance : ART with room to grow (cap 4096): how many categories each vigilance creates, and the accuracy; k-means of the same size as control
  continual : learn the memory on classes 0-4 first, then keep learning on 5-9 (no labels). Measure 5-way accuracy on 0-4
              with the memory after phase A and after phase B (forgetting), and on 5-9 after phase B (new learning)

usage: python relmem2.py confirm   [N_TRAIN N_TEST M SEEDS]   (env RHO)
       python relmem2.py vigilance [N_TRAIN N_TEST]
       python relmem2.py continual [N_TRAIN N_TEST M]         (env RHO)
"""
import os, sys, time
import numpy as np, torch
import relmem_lab as R
from minivisnet import subset, ridge, dev


def run_confirm(n_tr, n_te, M, seeds):
    res = {}
    for seed in range(seeds):
        Xtr, ytr, Xte, yte = subset(n_tr, n_te, seed=seed); Ttr, Tte = R.make_tokens(Xtr, Xte); C = {}
        for kind in ("part", "rel"):
            V = R.sample(Ttr, kind)
            for mode in ("random", "kmeans", "art"):
                mem = R.Memory(M, mode, seed=seed).fit(V); C[(kind, mode)] = (R.pooled_code(mem, Ttr, kind), R.pooled_code(mem, Tte, kind))
                res.setdefault((kind, mode), []).append(ridge(*C[(kind, mode)][:1], ytr, C[(kind, mode)][1], yte)[0])
        for mode in ("random", "kmeans", "art"):
            a, b = C[("part", mode)], C[("rel", mode)]
            res.setdefault(("both", mode), []).append(ridge(torch.cat([a[0], b[0]], 1), ytr, torch.cat([a[1], b[1]], 1), yte)[0])
        print(f"  seed {seed} done: " + "  ".join(f"{k[0]}/{k[1]} {v[-1]:.3f}" for k, v in res.items()), flush=True)
    print(f"\n  {'':8s} {'random':>15s} {'k-means':>15s} {'ART':>15s}   (mean +- spread over {seeds} seeds)")
    for kind in ("part", "rel", "both"):
        print(f"  {kind:8s} " + " ".join(f"{np.mean(res[(kind, m)]):8.3f} +-{np.std(res[(kind, m)]):.3f}" for m in ("random", "kmeans", "art")), flush=True)


def run_vigilance(n_tr, n_te):
    Xtr, ytr, Xte, yte = subset(n_tr, n_te); Ttr, Tte = R.make_tokens(Xtr, Xte); V = R.sample(Ttr, "rel")
    sims = (V[:2000] @ V[torch.randperm(len(V))[:2000].to(dev)].T).flatten()
    print(f"  cosine similarity between random relation vectors: median {float(sims.median()):.2f}, 90th pct {float(sims.kthvalue(int(0.9 * len(sims)))[0]):.2f}", flush=True)
    print(f"  {'vigilance':>9s} {'categories':>10s} {'ART acc':>8s} {'k-means same size':>18s}")
    for rho in [float(r) for r in os.environ.get("RHOS", "0.2,0.3,0.4,0.5,0.6").split(",")]:
        R.RHO = rho; mem = R.Memory(4096, "art").fit(V); n = mem.W.size(0)
        a = ridge(R.pooled_code(mem, Ttr, "rel"), ytr, R.pooled_code(mem, Tte, "rel"), yte)[0]
        km = R.Memory(n, "kmeans").fit(V); b = ridge(R.pooled_code(km, Ttr, "rel"), ytr, R.pooled_code(km, Tte, "rel"), yte)[0]
        print(f"  {rho:9.1f} {n:10d} {a:8.3f} {b:18.3f}", flush=True)


def run_continual(n_tr, n_te, M):
    Xtr, ytr, Xte, yte = subset(n_tr, n_te); Ttr, Tte = R.make_tokens(Xtr, Xte)
    A_tr, B_tr = np.where(ytr < 5)[0], np.where(ytr >= 5)[0]; A_te, B_te = np.where(yte < 5)[0], np.where(yte >= 5)[0]
    ix = lambda a: torch.tensor(a, device=dev)
    def acc(mem, tr, te):                                # 5-way read-out trained and tested on one task
        Ftr = R.pooled_code(mem, Ttr[ix(tr)], "rel"); Fte = R.pooled_code(mem, Tte[ix(te)], "rel")
        return ridge(Ftr, ytr[tr] % 5, Fte, yte[te] % 5, ncls=5)[0]
    VA, VB = R.sample(Ttr[ix(A_tr)], "rel"), R.sample(Ttr[ix(B_tr)], "rel")
    print(f"  relation memory, M={M}, ART vigilance {R.RHO}. Phase A = classes 0-4, phase B = classes 5-9 (memory keeps learning, no labels)")
    print(f"  {'memory':10s} {'A after A':>10s} {'A after B':>10s} {'forgetting':>11s} {'B after B':>10s} {'categories':>11s}")
    for mode in ("random", "kmeans", "art"):
        mem = R.Memory(M, mode).fit(VA); a1 = acc(mem, A_tr, A_te); nA = mem.W.size(0)
        if mode == "random": mem.W = torch.cat([mem.W[:M // 2], VB[:M - M // 2]])         # store half new examples (reservoir-like)
        else: mem.fit(VB, cont=True)
        a2 = acc(mem, A_tr, A_te); b2 = acc(mem, B_tr, B_te)
        print(f"  {mode:10s} {a1:10.3f} {a2:10.3f} {a1 - a2:+11.3f} {b2:10.3f} {str(nA) + '->' + str(mem.W.size(0)):>11s}", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]; a = [int(v) for v in sys.argv[2:]]
    print(f"device {dev} | torch {torch.__version__} | relmem2 {mode} {a} | vigilance {R.RHO}", flush=True); t = time.time()
    if mode == "confirm": run_confirm(*(a + [20000, 5000, 1024, 2][len(a):]))
    elif mode == "vigilance": run_vigilance(*(a + [10000, 2000][len(a):]))
    elif mode == "continual": run_continual(*(a + [20000, 5000, 1024][len(a):]))
    print(f"  total {time.time()-t:.0f}s", flush=True)

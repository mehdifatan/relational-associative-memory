"""Harder tests for the novelty gate: several context switches and a gradual switch (labels only in the read-outs).

Scenarios (relation memory on CIFAR tokens, streamed in chunks, one pass):
  switches : A (classes 0-2) -> B (3-5) -> C (6-9) -> A again
  gradual  : A (0-4) -> 20 chunks in which the share of B (5-9) grows linearly -> B
Memories:
  ART                          plain ART, everything stays plastic
  ART + maturation             always on: categories that have won often learn less (lr / (1 + wins/10))
  oracle consolidation         at each TRUE switch, the existing categories are consolidated (lr x 0.05) and replayed afterwards
  novelty gate                 same consolidation + replay, but triggered by the memory's own surprise: a jump (> Z_THR x noise) or a
                               slow sustained rise (CUSUM > CUSUM_H x noise) of surprise from chunk to chunk;
                               after K chunks the new context counts as familiar, the gate re-arms and can detect the next switch
Metrics:
  drift  : each context gets a frozen read-out at the end of its own phase; drift = its accuracy then minus at the end of the stream
  fresh  : 10-way accuracy of a newly trained read-out at the end of the stream (how good the final memory is overall)
  learn  : accuracy of each context's read-out at the end of its own phase (how well the memory learned it, plasticity)

usage: python relmem5.py switches|gradual [SEED N_TRAIN N_TEST M]     (env Z_THR=3, K_FAMILIAR=5)
"""
import os, sys, time, math, json
import numpy as np, torch, torch.nn.functional as F
import relmem_lab as R, relmem3 as R3
from minivisnet import subset, dev

R.RHO = R3.R.RHO = float(os.environ.get("RHO", 0.3)); Z_THR = float(os.environ.get("Z_THR", 4.0)); K_FAM = int(os.environ.get("K_FAMILIAR", 5))
CUSUM_H = float(os.environ.get("CUSUM_H", 8.0)); SIG_FLOOR = float(os.environ.get("SIG_FLOOR", 0.003))
CHUNK = 5000; LR = 0.05


class Stream:
    def __init__(self, M, policy, seed=0):
        self.M, self.policy, self.g = M, policy, torch.Generator().manual_seed(seed); self.W = None; self.wins = None; self.cons = None
        self.pool = None; self.prev = None; self.diffs = []; self.cusum = 0.0; self.trace = []; self.armed = True; self.since = 0; self.detected = []; self.step_i = 0

    @torch.no_grad()
    def code(self, V):                                   # triangle activation, as in the other memories
        d = (2 - 2 * (V @ self.W.T)).clamp_min(0).sqrt(); return (d.mean(-1, keepdim=True) - d).clamp_min(0)

    def consolidate(self):                                # current categories become stable; keep a copy for replay
        self.cons = torch.ones(self.W.size(0), dtype=torch.bool, device=dev)
        self.pool = self.W.clone() if self.pool is None else torch.cat([self.pool, self.W[len(self.pool):]]) if len(self.W) > len(self.pool) else self.pool

    @torch.no_grad()
    def step(self, v, boundary=False):
        self.step_i += 1
        if self.W is None: self.W = v[:1].clone(); self.wins = torch.zeros(1, device=dev); self.cons = torch.zeros(1, dtype=torch.bool, device=dev)
        nov = float(1 - (v @ self.W.T).max(1)[0].mean())
        if self.policy == "oracle" and boundary: self.consolidate()
        self.trace.append(round(nov, 3))                  # trace[i] = surprise at step i+1
        if self.policy == "gate":                         # CUSUM on chunk-to-chunk changes of surprise (detects abrupt AND slow rises)
            if self.prev is not None:
                d = nov - self.prev; sig = max(SIG_FLOOR, float(np.std(self.diffs[-8:]))) if len(self.diffs) >= 3 else 1.0   # noise from PREVIOUS changes only
                self.diffs.append(d)
                self.cusum = max(0.0, self.cusum + d - 0.5 * sig)
                if self.armed and self.step_i > 4 and (d > Z_THR * sig or self.cusum > CUSUM_H * sig):
                    self.consolidate(); self.detected.append(self.step_i); self.armed = False; self.since = 0; self.cusum = 0.0
                elif not self.armed:
                    self.since += 1
                    if self.since >= K_FAM: self.armed = True; self.cusum = 0.0          # new context familiar -> re-arm
            self.prev = nov
        if self.pool is not None and self.policy in ("oracle", "gate"):          # replay consolidated memories
            v = torch.cat([v, self.pool[torch.randint(0, len(self.pool), (len(v) // 2,), generator=self.g).to(dev)]])
        sim = v @ self.W.T; best, _ = sim.max(1); failm = best < R.RHO; fail = torch.nonzero(failm, as_tuple=False).squeeze(1); room = self.M - self.W.size(0)
        if len(fail) and room > 0:
            new = v[fail[torch.randperm(len(fail), generator=self.g)[:min(room, max(1, len(fail) // 20))].to(dev)]]
            self.W = torch.cat([self.W, new]); self.wins = torch.cat([self.wins, torch.zeros(len(new), device=dev)])
            self.cons = torch.cat([self.cons, torch.zeros(len(new), dtype=torch.bool, device=dev)])
        keep = ~failm
        if keep.sum() == 0: return
        vk = v[keep]; wk = (vk @ self.W.T).max(1)[1]
        acc = torch.zeros_like(self.W).index_add_(0, wk, vk); cnt = torch.bincount(wk, minlength=self.W.size(0)).float()
        lrk = torch.full_like(cnt, LR)
        if self.policy == "maturation": lrk = LR / (1 + self.wins / 10.0)
        if self.policy in ("oracle", "gate"): lrk = torch.where(self.cons, torch.full_like(cnt, LR * 0.05), lrk)
        self.W = F.normalize(self.W + lrk[:, None] * (acc - cnt[:, None] * self.W) / cnt.clamp_min(1)[:, None], dim=1); self.wins += cnt


def main(scen, seed, n_tr, n_te, M):
    Xtr, ytr, Xte, yte = subset(n_tr, n_te, seed=seed); Ttr, Tte = R.make_tokens(Xtr, Xte); ix = lambda a: torch.tensor(a, device=dev)
    ctx = {"A": [0, 1, 2], "B": [3, 4, 5], "C": [6, 7, 8, 9]} if scen == "switches" else {"A": [0, 1, 2, 3, 4], "B": [5, 6, 7, 8, 9]}
    tr_of = {k: np.where(np.isin(ytr, c))[0] for k, c in ctx.items()}; te_of = {k: np.where(np.isin(yte, c))[0] for k, c in ctx.items()}
    pools = {k: R3.sample_v(Ttr[ix(tr_of[k])], "rel", 100000) for k in ctx}
    g = torch.Generator().manual_seed(seed)
    def chunks(k, n=20): P = pools[k]; return [P[torch.randint(0, len(P), (CHUNK,), generator=g).to(dev)] for _ in range(n)]
    if scen == "switches": plan = [("A", chunks("A")), ("B", chunks("B")), ("C", chunks("C")), ("A", chunks("A"))]
    else:
        mix = []
        for t in range(20):
            p = (t + 1) / 21; nb = int(p * CHUNK); a, b = pools["A"], pools["B"]
            mix.append(torch.cat([a[torch.randint(0, len(a), (CHUNK - nb,), generator=g).to(dev)], b[torch.randint(0, len(b), (nb,), generator=g).to(dev)]]))
        plan = [("A", chunks("A")), ("A->B", mix), ("B", chunks("B"))]
    bounds = np.cumsum([0] + [len(c) for _, c in plan])[1:-1] + 1
    print(f"  scenario {scen}: phases {[p for p, _ in plan]}, true switches at chunk {[int(b) for b in bounds]}")
    def readout(mem, k):                                  # frozen read-out for context k with the categories that exist now
        nc = mem.W.size(0) * 4; lab = {c: i for i, c in enumerate(ctx[k])}; Fa = R3.pooled(mem, Ttr[ix(tr_of[k])], "rel")[:, :nc].double()
        mu, sd = Fa.mean(0), Fa.std(0) + 1e-6; A = (Fa - mu) / sd; Y = F.one_hot(torch.tensor([lab[c] for c in ytr[tr_of[k]]], device=dev), len(lab)).double() * 2 - 1
        Wr = R3._solve(A.T @ A + 100.0 * torch.eye(A.size(1), device=dev, dtype=A.dtype), A.T @ Y); yt = np.array([lab[c] for c in yte[te_of[k]]])
        return lambda m: float(((((R3.pooled(m, Tte[ix(te_of[k])], "rel")[:, :nc].double() - mu) / sd) @ Wr).argmax(1).cpu().numpy() == yt).mean())
    print(f"  {'memory':22s} {'learn (per context)':>26s} {'drift (per context)':>26s} {'mean drift':>10s} {'fresh 10-way':>12s}  detected switches")
    res = {}
    for name, pol in (("ART", "art"), ("ART + maturation", "maturation"), ("oracle consolidation", "oracle"), ("novelty gate", "gate")):
        mem = Stream(M, pol, seed); fr = {}; learn = {}; step = 0
        for k, cs in plan:
            for c in cs: step += 1; mem.step(c, boundary=step in bounds)
            if k in ctx and k not in fr: fr[k] = readout(mem, k); learn[k] = fr[k](mem)
        drift = {k: learn[k] - fr[k](mem) for k in fr}
        fresh = R3.ridge(R3.pooled(mem, Ttr, "rel"), ytr, R3.pooled(mem, Tte, "rel"), yte)[0]
        res[name] = dict(learn=learn, drift=drift, fresh=fresh, detected=mem.detected)
        print(f"  {name:22s} {' '.join(f'{k}:{learn[k]:.3f}' for k in learn):>26s} {' '.join(f'{k}:{drift[k]:+.3f}' for k in drift):>26s} "
              f"{np.mean(list(drift.values())):+10.3f} {fresh:12.3f}  {mem.detected if pol == 'gate' else ''}", flush=True)
        if pol == "gate": print("      surprise around the true switches:", {int(b): mem.trace[max(0, b - 4):b + 2] for b in bounds}, "(steps b-3 ... b+1)", flush=True)
    with open(f"relmem5_{scen}_seed{seed}.json", "w") as f: json.dump(res, f)


def summary():
    import glob
    for scen in ("switches", "gradual"):
        runs = [json.load(open(p)) for p in sorted(glob.glob(f"relmem5_{scen}_seed*.json"))]
        if not runs: continue
        print(f"\n  {scen}: {len(runs)} seeds\n  {'memory':22s} {'mean drift':>16s} {'mean learn':>11s} {'fresh 10-way':>13s}  detected switches per seed")
        for n in runs[0]:
            d = [np.mean(list(r[n]["drift"].values())) for r in runs]; l = [np.mean(list(r[n]["learn"].values())) for r in runs]
            print(f"  {n:22s} {np.mean(d):+8.3f} +- {np.std(d):.3f} {np.mean(l):11.3f} {np.mean([r[n]['fresh'] for r in runs]):13.3f}  {[r[n]['detected'] for r in runs] if n == 'novelty gate' else ''}")


if __name__ == "__main__":
    if sys.argv[1] == "summary": summary(); sys.exit()
    scen = sys.argv[1]; a = [int(v) for v in sys.argv[2:]]; seed, n_tr, n_te, M = (a + [0, 20000, 5000, 1536][len(a):])
    print(f"device {dev} | torch {torch.__version__} | relmem5 {scen} seed {seed} | vigilance {R.RHO}, z threshold {Z_THR}, familiar after {K_FAM} chunks", flush=True)
    t = time.time(); main(scen, seed, n_tr, n_te, M); print(f"  total {time.time()-t:.0f}s")

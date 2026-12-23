"""Continual learning with a frozen read-out (drift test), several seeds, plus two label-free LEARNING-RULE SELECTORS.

Rules compared (relation memory, M=1024; phase A = classes 0-4, phase B = classes 5-9; no labels in the memory):
  fixed rules : ART | ART + maturation | k-means | k-means + replay | ART + maturation + replay   (replay = snapshot at the phase switch,
                which is an oracle: the rule is told when the data changed)
  selectors   : novelty gate (thalamus / neuromodulator): the memory measures novelty itself (fraction of inputs failing vigilance).
                When novelty jumps above its running baseline, it switches to PROTECT (strong maturation + replay of a snapshot
                taken at that moment + recruitment); otherwise REFINE (plain update).  No oracle.
              : bandit: each chunk picks one rule {plain, maturation, replay, maturation+replay} by UCB on an intrinsic,
                label-free reward = how much the update improved the match on the current input  -  how much it moved the codes
                of a small reservoir of earlier inputs (a hippocampal buffer of unlabeled examples).
Outputs per seed a JSON line; 'summary' mode averages them.

usage: python relmem4.py run SEED [N_TRAIN N_TEST M]      python relmem4.py summary
"""
import os, sys, time, math, json
import numpy as np, torch, torch.nn.functional as F
import relmem_lab as R, relmem3 as R3
from minivisnet import subset, dev

R.RHO = R3.R.RHO = float(os.environ.get("RHO", 0.3))
Z_THR = float(os.environ.get("Z_THR", 3.0)); LAMBDA = float(os.environ.get("LAMBDA", 1.0))


class Controlled(R3.Mem):
    def __init__(self, M, policy, seed=0):
        super().__init__(M, "art", seed); self.policy = policy; self.nov_base = None; self.snap = None; self.reservoir = None
        self.log = []; self.arms = ["plain", "maturation", "replay", "mat+replay"]; self.n = np.zeros(4); self.q = np.zeros(4); self.t = 0
        self.rhist = []; self.seen = 2000

    def _step(self, v, lr, mat, replay_src, g):          # one ART chunk update with the chosen rule; returns novelty
        if replay_src is not None: v = torch.cat([v, replay_src[torch.randint(0, len(replay_src), (len(v) // 2,), generator=g).to(dev)]])
        sim = v @ self.W.T; best, win = sim.max(1); failm = best < self.rho; fail = torch.nonzero(failm, as_tuple=False).squeeze(1)
        room = self.M - self.W.size(0)
        if len(fail) and room > 0:
            new = v[fail[torch.randperm(len(fail), generator=g)[:min(room, max(1, len(fail) // 20))].to(dev)]]
            self.W = torch.cat([self.W, new]); self.wins = torch.cat([self.wins, torch.zeros(len(new), device=dev)])
        keep = ~failm
        if keep.sum() > 0:
            sim = v[keep] @ self.W.T; _, wk = sim.max(1); vk = v[keep]
            acc = torch.zeros_like(self.W).index_add_(0, wk, vk); cnt = torch.bincount(wk, minlength=self.W.size(0)).float()
            lrk = lr / (1 + self.wins / (10.0 if mat else 1e9))
            self.W = F.normalize(self.W + lrk[:, None] * (acc - cnt[:, None] * self.W) / cnt.clamp_min(1)[:, None], dim=1); self.wins += cnt
        return float(failm.float().mean())

    @torch.no_grad()
    def fit(self, V, epochs=2, chunk=5000, lr0=0.1, cont=False, replay=None):     # smaller chunks -> more decisions
        g = torch.Generator().manual_seed(self.seed); V = V[torch.randperm(len(V), generator=g).to(dev)]
        if not cont: self.W = V[:1].clone(); self.wins = torch.zeros(1, device=dev); self.seen = 0
        steps = epochs * math.ceil(len(V) / chunk); st = 0; phase = len(self.phases) if hasattr(self, "phases") else 0
        if not hasattr(self, "phases"): self.phases = []
        self.phases.append({"novelty": [], "arms": [0, 0, 0, 0], "switch": None})
        for ep in range(epochs):
            for s in range(0, len(V), chunk):
                v = V[s:s + chunk]; lr = lr0 * (1 - st / steps) + 1e-3; st += 1
                nov = float(1 - (v @ self.W.T).max(1)[0].mean())                  # surprise = 1 - mean best match (no threshold)
                self.phases[-1]["novelty"].append(round(nov, 3))
                if self.policy == "novelty":
                    if self.nov_base is None: self.nov_base, self.nov_var = nov, 1e-4
                    z = (nov - self.nov_base) / math.sqrt(self.nov_var + 1e-6)
                    if z > Z_THR and self.snap is None:                                # context change: surprise far above its familiar baseline
                        self.snap = self.W.clone(); self.phases[-1]["switch"] = (len(self.phases[-1]["novelty"]), round(z, 1))
                    self._step(v, lr, self.snap is not None, self.snap, g)
                    if self.snap is None:                                       # baseline statistics of familiar input
                        d = nov - self.nov_base; self.nov_base += 0.2 * d; self.nov_var = 0.8 * (self.nov_var + 0.2 * d * d)
                else:                                                            # UCB bandit, rewards normalised by their running spread
                    if self.reservoir is None: self.reservoir = v[:2000].clone()
                    self.t += 1; sd = max(1e-6, float(np.std(self.rhist))) if len(self.rhist) > 3 else 1.0
                    ucb = self.q / sd + np.sqrt(2 * np.log(self.t) / np.maximum(self.n, 1e-9)); ucb[self.n == 0] = 1e9; a = int(np.argmax(ucb))
                    old = self.reservoir @ self.W.T; before = float((v @ self.W.T).max(1)[0].mean()); nW = self.W.size(0)
                    self._step(v, lr, a in (1, 3), self.reservoir if a in (2, 3) else None, g)
                    after = float((v @ self.W.T).max(1)[0].mean()); shift = float((self.reservoir @ self.W[:nW].T - old[:, :nW]).abs().mean())
                    r = (after - before) - LAMBDA * shift; self.rhist.append(r); self.n[a] += 1; self.q[a] += (r - self.q[a]) / self.n[a]
                    self.phases[-1]["arms"][a] += 1
                    for x in v[torch.randint(0, len(v), (200,), generator=g).to(dev)]:   # reservoir sampling: uniform over everything seen so far
                        self.seen += 1; j = int(torch.randint(0, self.seen, (1,), generator=g))
                        if j < len(self.reservoir): self.reservoir[j] = x
        return self


def run(seed, n_tr, n_te, M):
    Xtr, ytr, Xte, yte = subset(n_tr, n_te, seed=seed); Ttr, Tte = R.make_tokens(Xtr, Xte); ix = lambda a: torch.tensor(a, device=dev)
    A_tr, B_tr = np.where(ytr < 5)[0], np.where(ytr >= 5)[0]; A_te, B_te = np.where(yte < 5)[0], np.where(yte >= 5)[0]
    def acc(mem, tr, te): return R3.ridge(R3.pooled(mem, Ttr[ix(tr)], "rel"), ytr[tr] % 5, R3.pooled(mem, Tte[ix(te)], "rel"), yte[te] % 5, ncls=5)[0]
    def frozen_readout(mem):
        nc = mem.W.size(0) * 4; Fa = R3.pooled(mem, Ttr[ix(A_tr)], "rel")[:, :nc].double(); mu, sd = Fa.mean(0), Fa.std(0) + 1e-6; A = (Fa - mu) / sd
        Y = F.one_hot(torch.tensor(ytr[A_tr] % 5, device=dev), 5).double() * 2 - 1; Wr = R3._solve(A.T @ A + 100.0 * torch.eye(A.size(1), device=dev, dtype=A.dtype), A.T @ Y)
        return lambda m: float(((((R3.pooled(m, Tte[ix(A_te)], "rel")[:, :nc].double() - mu) / sd) @ Wr).argmax(1).cpu().numpy() == yte[A_te] % 5).mean())
    VA, VB = R3.sample_v(Ttr[ix(A_tr)], "rel"), R3.sample_v(Ttr[ix(B_tr)], "rel"); out = {"seed": seed}
    rows = [("ART", lambda: R3.Mem(M // 2, "art", seed=seed), False), ("ART + maturation", lambda: R3.Mem(M // 2, "art", seed=seed, maturation=True), False),
            ("k-means", lambda: R3.Mem(M, "kmeans", seed=seed), False), ("k-means + replay", lambda: R3.Mem(M, "kmeans", seed=seed), True),
            ("ART + maturation + replay", lambda: R3.Mem(M // 2, "art", seed=seed, maturation=True), True),
            ("SELECTOR: novelty gate", lambda: Controlled(M // 2, "novelty", seed), False)]
    if os.environ.get("BANDIT", "0") == "1": rows.append(("SELECTOR: bandit", lambda: Controlled(M // 2, "bandit", seed), False))
    print(f"  seed {seed}\n  {'memory':28s} {'frozen A':>9s} {'after B':>8s} {'drift':>7s} {'B acc':>7s} {'categories':>11s}")
    for name, make, rep in rows:
        mem = make().fit(VA); nA = mem.W.size(0); fr = frozen_readout(mem); f1 = fr(mem)
        mem.M = M; mem.fit(VB, cont=True, replay=mem.W.clone() if rep else None); f2 = fr(mem); b = acc(mem, B_tr, B_te)
        out[name] = dict(f1=f1, f2=f2, drift=f1 - f2, b=b)
        if isinstance(mem, Controlled) and mem.policy == "novelty": out[name]["switch"] = mem.phases[1]["switch"]
        print(f"  {name:28s} {f1:9.3f} {f2:8.3f} {f1 - f2:+7.3f} {b:7.3f} {str(nA) + '->' + str(mem.W.size(0)):>11s}", flush=True)
        if isinstance(mem, Controlled):
            for k, ph in enumerate(mem.phases):
                nv = ph["novelty"]; tag = "A" if k == 0 else "B"
                if mem.policy == "novelty": print(f"      phase {tag}: surprise first/last {nv[0]}/{nv[-1]}, switch (step, z) {ph['switch']}", flush=True)
                else: print(f"      phase {tag}: rule choices " + ", ".join(f"{n} {c}" for n, c in zip(mem.arms, ph['arms'])), flush=True)
            if mem.policy == "novelty": print("      surprise trace phase B (first 12):", mem.phases[1]["novelty"][:12], flush=True)
    with open(f"relmem4_seed{seed}.json", "w") as f: json.dump(out, f)


def summary():
    import glob; runs = [json.load(open(p)) for p in sorted(glob.glob("relmem4_seed*.json"))]; names = [k for k in runs[0] if k != "seed"]
    print(f"  {len(runs)} seeds\n  {'memory':28s} {'drift (mean +- sd)':>20s} {'frozen A before':>16s} {'B acc':>8s}")
    for n in names:
        d = [r[n]["drift"] for r in runs if n in r]
        if not d: continue
        print(f"  {n:28s} {np.mean(d):+10.3f} +- {np.std(d):.3f} {np.mean([r[n]['f1'] for r in runs if n in r]):16.3f} {np.mean([r[n]['b'] for r in runs if n in r]):8.3f}")
    sw = [r["SELECTOR: novelty gate"].get("switch") for r in runs if "SELECTOR: novelty gate" in r]
    print(f"  novelty gate switch (step in phase B, z) per seed: {sw}")


if __name__ == "__main__":
    if sys.argv[1] == "summary": summary()
    else:
        a = [int(v) for v in sys.argv[2:]]; seed, n_tr, n_te, M = (a + [0, 20000, 5000, 1024][len(a):])
        print(f"device {dev} | torch {torch.__version__} | relmem4 seed {seed} | vigilance {R.RHO}", flush=True); t = time.time(); run(seed, n_tr, n_te, M); print(f"  total {time.time()-t:.0f}s")

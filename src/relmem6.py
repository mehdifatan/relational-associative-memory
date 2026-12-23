"""Five ideas from the cortico-thalamic-basal ganglia connectivity work, tested on the relational ART memory (labels only in read-outs).

Experiment "static"  (ideas 1 and 5, 10-way CIFAR accuracy, same total memory size in every variant)
  shared memory          one front end over all 3 Gabor frequencies -> one relation memory                         (baseline)
  modules                idea 1: 3 frequency streams, each with its OWN relation memory and its own vigilance loop
  hub on raw streams     control: one memory over the 3 streams' tokens concatenated (integration without modules)
  hub on module outputs  idea 5: modules send their best-matching stored relation (their recall) to a hub memory
  modules + hub          idea 1 + 5: module codes and hub code side by side

Experiment "continual" (ideas 2, 3, 4; stream A -> B -> C -> A, or A -> gradual mixture -> B; drift seen by frozen read-outs)
  ART, ART + maturation  references (maturation = learning rate falls with a category's age)
  self gate              earlier novelty gate: the memory's own surprise triggers consolidation + replay
  monitor gate           idea 2: a SEPARATE memory (never consolidated or replayed) computes surprise; it acts one way on the
                         main memory. Tests whether this fixes the missed B -> C switch (replay had raised the self-surprise baseline)
  module selection       idea 3 (basal ganglia as selector): a pool of memory modules; only the selected one learns. When the
                         active module's surprise jumps, the selector re-uses a module that finds the data familiar, or recruits
                         a new one. Inactive modules are frozen.
  target plasticity      idea 4: each category learns slower in proportion to how much the frozen read-outs downstream rely on
                         it (a retrograde "this connection is used" signal): lr_k = lr / (1 + C_T * importance_k / mean importance)
  age + target           maturation and target plasticity together

usage: python relmem6.py static    [SEED N_TRAIN N_TEST M]
       python relmem6.py switches  [SEED N_TRAIN N_TEST M]
       python relmem6.py gradual   [SEED N_TRAIN N_TEST M]
       python relmem6.py summary
"""
import os, sys, time, json, glob
import numpy as np, torch, torch.nn.functional as F
import relmem_lab as R, relmem3 as R3
from minivisnet import subset, ridge, dev, FrontEnd, HebbWTA, gabor_bank, _solve

R.RHO = R3.R.RHO = float(os.environ.get("RHO", 0.3))
Z_THR = float(os.environ.get("Z_THR", 4.0)); K_FAM = int(os.environ.get("K_FAMILIAR", 5)); CUSUM_H = float(os.environ.get("CUSUM_H", 8.0))
SIG_FLOOR = float(os.environ.get("SIG_FLOOR", 0.003)); C_T = float(os.environ.get("C_T", 20.0)); MAX_MODS = int(os.environ.get("MAX_MODULES", 4)); MIN_JUMP = float(os.environ.get("MIN_JUMP", 0.005))
CHUNK = int(os.environ.get("CHUNK", 5000)); N_CHUNKS = int(os.environ.get("N_CHUNKS", 20)); LR = 0.05


# ------------------------------------------------------------------ tokens
@torch.no_grad()
def tokens(fe, K, D, Xtr, Xte, seed=0, bs=100):
    """front end -> fixed random 256/128-unit layer -> 8x8 grid -> PCA-whitened to D dims (no labels)"""
    l1 = HebbWTA(fe.C, K, seed=seed)
    def tok(X):
        out = []
        for s in range(0, len(X), bs): out.append(F.adaptive_avg_pool2d(l1(fe(torch.tensor(X[s:s + bs], device=dev))), 8).permute(0, 2, 3, 1))
        return torch.cat(out)
    Ttr, Tte = tok(Xtr), tok(Xte); flat = Ttr.reshape(-1, Ttr.size(-1)); mu = flat.mean(0)
    sub = (flat[torch.randperm(len(flat), generator=torch.Generator().manual_seed(0))[:40000].to(dev)] - mu).double()
    S, U = (torch.linalg.eigh(sub.T @ sub / len(sub)) if hasattr(torch, "linalg") and hasattr(torch.linalg, "eigh") else torch.symeig(sub.T @ sub / len(sub), eigenvectors=True))
    S, U = S.flip(0)[:D], U.flip(1)[:, :D]; P = (U / torch.sqrt(S + 0.1 * S.mean())).float()
    return F.normalize((Ttr - mu) @ P, dim=-1), F.normalize((Tte - mu) @ P, dim=-1)


def stream_frontends(n_oris=8):                          # one front end per Gabor frequency (same 3 frequencies as the shared one)
    fes = []
    for f in [0.06 * (0.40 / 0.06) ** (k / 2) for k in range(3)]:
        fe = FrontEnd(1, n_oris); fe.banks = [(r.to(dev), i.to(dev), z) for r, i, z in gabor_bank(1, n_oris, fmin=f, fmax=f)[0]]; fe.cpp = [f]; fes.append(fe)
    return fes


# ------------------------------------------------------------------ experiment 1: modules and hub (ideas 1, 5)
def recall(mem, V):                                      # a module's output: its best-matching stored relation (closed-loop recall)
    return mem.W[(V @ mem.W.T).max(-1)[1]]


def hub_vectors(mods, Ts):                               # Ts: list of token tensors (same images) -> [n,8,8,8, 3*2d]
    return F.normalize(torch.cat([recall(m, R.pairs(T)) for m, T in zip(mods, Ts)], -1), dim=-1)


def pooled_fn(code_fn, n, bs=20):                        # code_fn(slice) -> [b,8,8,8,M]; mean over offsets, 2x2 pooling
    out = []
    for s in range(0, n, bs):
        c = code_fn(slice(s, min(n, s + bs))).mean(3); out.append(F.adaptive_avg_pool2d(c.permute(0, 3, 1, 2), 2).reshape(c.size(0), -1))
    return torch.cat(out)


def run_static(seed, n_tr, n_te, M):
    Xtr, ytr, Xte, yte = subset(n_tr, n_te, seed=seed); t0 = time.time()
    Str, Ste = tokens(FrontEnd(3, 8), 256, 64, Xtr, Xte)                                            # shared tokens, D=64
    streams = [tokens(fe, 128, 32, Xtr, Xte, seed=1 + i) for i, fe in enumerate(stream_frontends())]   # 3 streams, D=32 each
    Rtr, Rte = F.normalize(torch.cat([s[0] for s in streams], -1), dim=-1), F.normalize(torch.cat([s[1] for s in streams], -1), dim=-1)
    print(f"  tokens ready ({time.time()-t0:.0f}s): shared {tuple(Str.shape)}, 3 streams x {streams[0][0].size(-1)} dims", flush=True)
    res = {}
    def report(name, Ftr, Fte, extra=""):
        acc = ridge(Ftr, ytr, Fte, yte)[0]; res[name] = acc; print(f"  {name:28s} dims {Ftr.size(1):5d}  acc {acc:.3f}  {extra}", flush=True)
    def fitmem(T, m, s=0): return R3.Mem(m, "art", seed=seed + s).fit(R3.sample_v(T, "rel", 200000))
    def code_of(mem, T): return pooled_fn(lambda sl: mem.code(R.pairs(T[sl])), len(T))
    mem = fitmem(Str, M); report("shared memory", code_of(mem, Str), code_of(mem, Ste))
    m3 = M // 3; mods = [fitmem(s[0], m3, i) for i, s in enumerate(streams)]
    Mtr = torch.cat([code_of(m, s[0]) for m, s in zip(mods, streams)], 1); Mte = torch.cat([code_of(m, s[1]) for m, s in zip(mods, streams)], 1)
    report("modules (idea 1)", Mtr, Mte, f"3 x {m3} categories")
    hr = fitmem(Rtr, M); report("hub on raw streams (control)", code_of(hr, Rtr), code_of(hr, Rte))
    def hub_codes(mods, hub, side):
        Ts = [s[side] for s in streams]; return pooled_fn(lambda sl: hub.code(hub_vectors(mods, [T[sl] for T in Ts])), len(Ts[0]))
    def fit_hub(mods, m):
        g = torch.Generator().manual_seed(1); idx = torch.randperm(n_tr, generator=g)[:200000 // 512 + 1].to(dev)
        V = hub_vectors(mods, [s[0][idx] for s in streams]).reshape(-1, 6 * 32); V = V[torch.randperm(len(V), generator=g)[:200000].to(dev)]
        return R3.Mem(m, "art", seed=seed + 7).fit(V)
    hub = fit_hub(mods, M); report("hub on module outputs (5)", hub_codes(mods, hub, 0), hub_codes(mods, hub, 1))
    m4 = M // 4; mods4 = [fitmem(s[0], m4, i) for i, s in enumerate(streams)]; hub4 = fit_hub(mods4, m4)
    Ctr = torch.cat([code_of(m, s[0]) for m, s in zip(mods4, streams)] + [hub_codes(mods4, hub4, 0)], 1)
    Cte = torch.cat([code_of(m, s[1]) for m, s in zip(mods4, streams)] + [hub_codes(mods4, hub4, 1)], 1)
    report("modules + hub (1 + 5)", Ctr, Cte, f"4 x {m4} categories")
    with open(f"relmem6_static_seed{seed}.json", "w") as f: json.dump(res, f)


# ------------------------------------------------------------------ experiment 2: continual learning (ideas 2, 3, 4)
class Detector:                                          # change detector on a surprise series (as in the earlier novelty gate)
    def __init__(self): self.prev = None; self.diffs = []; self.cusum = 0.0; self.armed = True; self.since = 0; self.n = 0
    def update(self, s):
        self.n += 1; fire = False
        if self.prev is not None:
            d = s - self.prev; sig = max(SIG_FLOOR, float(np.std(self.diffs[-8:]))) if len(self.diffs) >= 3 else 1.0   # noise from earlier changes only
            self.diffs.append(d); self.cusum = max(0.0, self.cusum + d - 0.5 * sig)
            if self.armed and self.n > 4 and (d > Z_THR * sig or self.cusum > CUSUM_H * sig): fire = True; self.disarm()
            elif not self.armed:
                self.since += 1
                if self.since >= K_FAM: self.armed = True; self.cusum = 0.0
        self.prev = s; return fire
    def disarm(self): self.armed = False; self.since = 0; self.cusum = 0.0


class Stream:
    """One ART relation memory. policy: art | maturation | target | age+target | self_gate | consolidated (gate driven from outside)"""
    def __init__(self, M, policy, seed=0):
        self.M, self.policy, self.g = M, policy, torch.Generator().manual_seed(seed); self.W = None; self.wins = None; self.cons = None
        self.imp = None; self.pool = None; self.det = Detector(); self.detected = []; self.step_i = 0

    def surprise(self, v): return 1.0 if self.W is None else float(1 - (v @ self.W.T).max(1)[0].mean())

    @torch.no_grad()
    def code(self, V):                                   # triangle code, padded with zeros to M (categories not yet recruited)
        sim = V @ self.W.T; d = (2 - 2 * sim).clamp_min(0).sqrt(); a = (d.mean(-1, keepdim=True) - d).clamp_min(0)
        return F.pad(a, (0, self.M - a.size(-1)))

    def consolidate(self):
        self.cons = torch.ones(self.W.size(0), dtype=torch.bool, device=dev)
        self.pool = self.W.clone() if self.pool is None else (torch.cat([self.pool, self.W[len(self.pool):]]) if len(self.W) > len(self.pool) else self.pool)

    def add_importance(self, imp):                       # retrograde signal from a frozen read-out: how much it relies on each category
        self.imp = imp[: self.M].clone() if self.imp is None else self.imp + imp[: self.M]

    @torch.no_grad()
    def step(self, v, consolidate_now=False):
        self.step_i += 1
        if self.W is None:
            self.W = v[:1].clone(); self.wins = torch.zeros(1, device=dev); self.cons = torch.zeros(1, dtype=torch.bool, device=dev)
        nov = self.surprise(v)
        if self.policy == "self_gate" and self.det.update(nov): consolidate_now = True; self.detected.append(self.step_i)
        if consolidate_now: self.consolidate()
        if self.pool is not None:
            v = torch.cat([v, self.pool[torch.randint(0, len(self.pool), (len(v) // 2,), generator=self.g).to(dev)]])   # replay
        sim = v @ self.W.T; best, _ = sim.max(1); failm = best < R.RHO; fail = torch.nonzero(failm, as_tuple=False).squeeze(1); room = self.M - self.W.size(0)
        if len(fail) and room > 0:
            new = v[fail[torch.randperm(len(fail), generator=self.g)[:min(room, max(1, len(fail) // 20))].to(dev)]]
            self.W = torch.cat([self.W, new]); self.wins = torch.cat([self.wins, torch.zeros(len(new), device=dev)])
            self.cons = torch.cat([self.cons, torch.zeros(len(new), dtype=torch.bool, device=dev)])
        keep = ~failm
        if keep.sum() == 0: return nov
        vk = v[keep]; wk = (vk @ self.W.T).max(1)[1]
        acc = torch.zeros_like(self.W).index_add_(0, wk, vk); cnt = torch.bincount(wk, minlength=self.W.size(0)).float()
        lrk = torch.full_like(cnt, LR)
        if self.policy in ("maturation", "age+target"): lrk = lrk / (1 + self.wins / 10.0)
        if self.policy in ("target", "age+target") and self.imp is not None:
            imp = F.pad(self.imp, (0, self.W.size(0) - len(self.imp)))[: self.W.size(0)]
            lrk = lrk / (1 + C_T * imp / imp[imp > 0].mean().clamp_min(1e-12))
        lrk = torch.where(self.cons, lrk * 0.05, lrk)
        self.W = F.normalize(self.W + lrk[:, None] * (acc - cnt[:, None] * self.W) / cnt.clamp_min(1)[:, None], dim=1); self.wins += cnt
        return nov


class MonitorGate:
    """idea 2: a separate memory (plain ART, no replay, never consolidated) provides the surprise; one-way effect on the main memory"""
    def __init__(self, M, seed): self.main = Stream(M, "consolidated", seed); self.mon = Stream(M, "art", seed + 100); self.det = Detector(); self.detected = []; self.n = 0
    def step(self, v):
        self.n += 1; fire = self.det.update(self.mon.surprise(v)); self.mon.step(v)
        if fire: self.detected.append(self.n)
        self.main.step(v, consolidate_now=fire)
    def code(self, V): return self.main.code(V)
    @property
    def M(self): return self.main.M


class Selector:
    """idea 3: basal-ganglia-like selection of WHICH module learns. Only the active module is plastic."""
    def __init__(self, M, seed):
        self.m = M // MAX_MODS; self.mods = [Stream(self.m, "art", seed)]; self.active = 0; self.base = [[]]; self.det = Detector()
        self.detected = []; self.n = 0; self.history = []; self.seed = seed
    @property
    def M(self): return self.m * MAX_MODS
    def step(self, v):
        self.n += 1; sur = [m.surprise(v) for m in self.mods]; a = self.active
        if self.det.update(sur[a]):
            self.detected.append(self.n); jump = sur[a] - np.mean(self.base[a][-5:] or [sur[a]])
            gap = [sur[i] - np.mean(self.base[i][-5:] or [1.0]) if i != a else np.inf for i in range(len(self.mods))]
            j = int(np.argmin(gap))
            if jump < MIN_JUMP: pass                                                        # surprise did not really rise: false alarm, keep the module
            elif gap[j] < 0.5 * jump: self.active = j                                       # a module finds this familiar: re-use it
            elif len(self.mods) < MAX_MODS:                                                 # nothing familiar: recruit a new module
                self.mods.append(Stream(self.m, "art", self.seed + len(self.mods))); self.base.append([]); self.active = len(self.mods) - 1
            else: self.active = j
            self.det = Detector(); self.det.prev = None
        self.history.append(self.active)
        s = self.mods[self.active].step(v); self.base[self.active].append(s)
    def code(self, V):
        out = [m.code(V) if m.W is not None else torch.zeros(*V.shape[:-1], self.m, device=dev) for m in self.mods]
        out += [torch.zeros(*V.shape[:-1], self.m, device=dev)] * (MAX_MODS - len(self.mods)); return torch.cat(out, -1)


def run_continual(scen, seed, n_tr, n_te, M):
    Xtr, ytr, Xte, yte = subset(n_tr, n_te, seed=seed); Ttr, Tte = R.make_tokens(Xtr, Xte); ix = lambda a: torch.tensor(a, device=dev)
    ctx = {"A": [0, 1, 2], "B": [3, 4, 5], "C": [6, 7, 8, 9]} if scen == "switches" else {"A": [0, 1, 2, 3, 4], "B": [5, 6, 7, 8, 9]}
    tr_of = {k: np.where(np.isin(ytr, c))[0] for k, c in ctx.items()}; te_of = {k: np.where(np.isin(yte, c))[0] for k, c in ctx.items()}
    pools = {k: R3.sample_v(Ttr[ix(tr_of[k])], "rel", 100000) for k in ctx}; g = torch.Generator().manual_seed(seed)
    def draw(k, n): P = pools[k]; return P[torch.randint(0, len(P), (n,), generator=g).to(dev)]
    def chunks(k): return [draw(k, CHUNK) for _ in range(N_CHUNKS)]
    if scen == "switches": plan = [("A", chunks("A")), ("B", chunks("B")), ("C", chunks("C")), ("A", chunks("A"))]
    else:
        mix = [torch.cat([draw("A", CHUNK - int((t + 1) / (N_CHUNKS + 1) * CHUNK)), draw("B", int((t + 1) / (N_CHUNKS + 1) * CHUNK))]) for t in range(N_CHUNKS)]
        plan = [("A", chunks("A")), ("A->B", mix), ("B", chunks("B"))]
    bounds = [int(b) for b in np.cumsum([0] + [len(c) for _, c in plan])[1:-1] + 1]
    print(f"  scenario {scen}: phases {[p for p, _ in plan]}, true switches at chunk {bounds}", flush=True)
    def pooled(mem, T): return pooled_fn(lambda sl: mem.code(R.pairs(T[sl])), len(T))
    def readout(mem, k):                                  # frozen read-out for context k; also returns per-category importance
        lab = {c: i for i, c in enumerate(ctx[k])}; Fa = pooled(mem, Ttr[ix(tr_of[k])]).double()
        mu, sd = Fa.mean(0), Fa.std(0) + 1e-6; A = (Fa - mu) / sd; Y = F.one_hot(torch.tensor([lab[c] for c in ytr[tr_of[k]]], device=dev), len(lab)).double() * 2 - 1
        Wr = _solve(A.T @ A + 100.0 * torch.eye(A.size(1), device=dev, dtype=A.dtype), A.T @ Y); yt = np.array([lab[c] for c in yte[te_of[k]]])
        imp = ((Wr / sd[:, None]) ** 2).sum(1).reshape(-1, 4).sum(1).float()       # dims are ordered category-major (k*4 + region)
        imp = imp * (Fa.std(0).reshape(-1, 4).sum(1).float() > 0)                     # only categories that exist
        return (lambda m: float(((((pooled(m, Tte[ix(te_of[k])]).double() - mu) / sd) @ Wr).argmax(1).cpu().numpy() == yt).mean())), imp
    makers = [("ART", lambda: Stream(M, "art", seed)), ("ART + maturation", lambda: Stream(M, "maturation", seed)),
              ("self gate", lambda: Stream(M, "self_gate", seed)), ("monitor gate (2)", lambda: MonitorGate(M, seed)),
              ("module selection (3)", lambda: Selector(M, seed)), ("target plasticity (4)", lambda: Stream(M, "target", seed)),
              ("age + target (4)", lambda: Stream(M, "age+target", seed))]
    only = os.environ.get("ONLY"); makers = [m for m in makers if not only or any(o.strip() in m[0] for o in only.split(","))]
    print(f"  {'memory':22s} {'learn (per context)':>28s} {'drift (per context)':>28s} {'mean drift':>10s} {'fresh 10-way':>12s}  detected", flush=True)
    res = {}
    for name, make in makers:
        t = time.time(); mem = make(); fr = {}; learn = {}; step = 0
        for k, cs in plan:
            for c in cs: step += 1; mem.step(c)
            if k in ctx and k not in fr:
                fr[k], imp = readout(mem, k); learn[k] = fr[k](mem)
                if isinstance(mem, Stream): mem.add_importance(imp)
        drift = {k: learn[k] - fr[k](mem) for k in fr}
        Ftr, Fte = pooled(mem, Ttr), pooled(mem, Tte); keep = Ftr.std(0) > 0; fresh = ridge(Ftr[:, keep], ytr, Fte[:, keep], yte)[0]
        det = getattr(mem, "detected", []); extra = ""
        if isinstance(mem, Selector): extra = f" modules used {len(mem.mods)}, active per phase " + str([mem.history[b - 2] for b in bounds] + [mem.history[-1]])
        res[name] = dict(learn=learn, drift=drift, fresh=fresh, detected=det, time=time.time() - t,
                         modules=(mem.history[::5] if isinstance(mem, Selector) else None))
        print(f"  {name:22s} {' '.join(f'{k}:{learn[k]:.3f}' for k in learn):>28s} {' '.join(f'{k}:{drift[k]:+.3f}' for k in drift):>28s} "
              f"{np.mean(list(drift.values())):+10.3f} {fresh:12.3f}  {det if name in ('self gate', 'monitor gate (2)', 'module selection (3)') else ''}{extra}  ({time.time()-t:.0f}s)", flush=True)
    with open(f"relmem6_{scen}_seed{seed}.json", "w") as f: json.dump(dict(bounds=bounds, res=res), f)


def summary():
    runs = [json.load(open(p)) for p in sorted(glob.glob("relmem6_static_seed*.json"))]
    if runs:
        print(f"\n  static, 10-way accuracy, {len(runs)} seed(s)")
        for n in runs[0]: a = [r[n] for r in runs]; print(f"  {n:28s} {np.mean(a):.3f} +- {np.std(a):.3f}")
    for scen in ("switches", "gradual"):
        runs = [json.load(open(p)) for p in sorted(glob.glob(f"relmem6_{scen}_seed*.json"))]
        if not runs: continue
        print(f"\n  {scen}: {len(runs)} seed(s), true switches at {runs[0]['bounds']}\n  {'memory':22s} {'mean drift':>16s} {'mean learn':>11s} {'fresh 10-way':>13s}  detected per seed")
        for n in runs[0]["res"]:
            rr = [r["res"][n] for r in runs]; d = [np.mean(list(x["drift"].values())) for x in rr]; l = [np.mean(list(x["learn"].values())) for x in rr]
            print(f"  {n:22s} {np.mean(d):+8.3f} +- {np.std(d):.3f} {np.mean(l):11.3f} {np.mean([x['fresh'] for x in rr]):13.3f}  {[x['detected'] for x in rr] if rr[0]['detected'] else ''}")


if __name__ == "__main__":
    if sys.argv[1] == "summary": summary(); sys.exit()
    what = sys.argv[1]; a = [int(v) for v in sys.argv[2:]]; seed, n_tr, n_te, M = (a + [0, 20000, 5000, 1536 if what != "static" else 1024][len(a):])
    print(f"device {dev} | torch {torch.__version__} | relmem6 {what} seed {seed} | {n_tr}/{n_te} images, M {M}, vigilance {R.RHO}", flush=True)
    t = time.time(); run_static(seed, n_tr, n_te, M) if what == "static" else run_continual(what, seed, n_tr, n_te, M); print(f"  total {time.time()-t:.0f}s", flush=True)

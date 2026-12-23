"""All shared ideas as switches on the relational ART memory (labels only in the ridge read-out).

Base: CIFAR -> fixed front end -> 8x8 tokens -> ART memories of PARTS and of RELATIONS (token pairs) -> pooled code -> ridge.
Switches (one at a time against the base, same seed and data):
  maturation   (neurogenesis)       each category's learning rate falls with its age: lr_k = lr0 / (1 + wins_k / TAU)
  adaptive ρ   (thalamic update)    vigilance adapts so that a target fraction of inputs counts as "new"
  code: divnorm                     divisive normalisation across categories  r^2 / (sigma^2 + sum r^2)
  code: top-k  (mushroom body)      only the 5 % most similar categories respond
  code: sim-inhibition              categories inhibit each other in proportion to how similar their stored patterns are
  attention: Hopfield (memory keys) unsupervised self-attention inside the image: keys = each token's memory code,
                                    context_i = sum_j softmax(beta * k_i . k_j) token_j   (no trained weights)
  attention: neighbours (control)   context = mean of the 8 neighbouring tokens (positional mixing)
continual: classes 0-4 then 5-9: ART, ART + maturation, k-means, k-means + replay of stored categories (hippocampal replay)

usage: python relmem3.py ablation  [N_TRAIN N_TEST M]
       python relmem3.py continual [N_TRAIN N_TEST M]
"""
import os, sys, time, math
import numpy as np, torch, torch.nn.functional as F
import relmem_lab as R
from minivisnet import subset, ridge, dev

TAU = float(os.environ.get("TAU", 50)); TARGET_NEW = float(os.environ.get("TARGET_NEW", 0.05)); BETA = float(os.environ.get("BETA", 10))
R.RHO = float(os.environ.get("RHO", 0.3))


class Mem(R.Memory):
    def __init__(self, M, mode, seed=0, maturation=False, adaptive=False, code="triangle", surprise=False):
        super().__init__(M, mode, seed); self.mat, self.adapt, self.codev, self.rho, self.surp = maturation, adaptive, code, R.RHO, surprise; self.wins = None

    @torch.no_grad()
    def fit(self, V, epochs=2, chunk=20000, lr0=0.1, cont=False, replay=None):
        g = torch.Generator().manual_seed(self.seed); V = V[torch.randperm(len(V), generator=g).to(dev)]
        if not cont:
            self.W = V[:1].clone() if self.mode == "art" else V[:self.M].clone(); self.wins = torch.zeros(self.W.size(0), device=dev)
        if self.mode == "random": return self
        steps = epochs * math.ceil(len(V) / chunk); st = 0
        for ep in range(epochs):
            for s in range(0, len(V), chunk):
                v = V[s:s + chunk]
                if replay is not None: v = torch.cat([v, replay[torch.randint(0, len(replay), (len(v) // 2,), generator=g).to(dev)]])   # replay old memories
                sim = v @ self.W.T; best, win = sim.max(1); lr = lr0 * (1 - st / steps) + 1e-3; st += 1; keep = torch.ones_like(best, dtype=torch.bool)
                if self.mode == "art":
                    failm = best < self.rho; fail = torch.nonzero(failm, as_tuple=False).squeeze(1); room = self.M - self.W.size(0)
                    if self.adapt: self.rho = float(min(0.95, max(0.0, self.rho - 0.5 * (failm.float().mean() - TARGET_NEW))))   # thalamic update signal
                    if len(fail) and room > 0:
                        new = v[fail[torch.randperm(len(fail), generator=g)[:min(room, max(1, len(fail) // 20))].to(dev)]]
                        self.W = torch.cat([self.W, new]); self.wins = torch.cat([self.wins, torch.zeros(len(new), device=dev)])
                    keep[fail] = False
                    if keep.sum() == 0: continue
                    sim = v @ self.W.T; best, win = sim.max(1)
                wk, vk = win[keep], v[keep]
                if self.surp:                                                    # three-factor: update scaled by surprise (1 - match), Titans-like
                    sw = (1 - best[keep]).clamp_min(0); acc = torch.zeros_like(self.W).index_add_(0, wk, vk * sw[:, None])
                    cnt = torch.zeros(self.W.size(0), device=dev).index_add_(0, wk, sw)
                else:
                    acc = torch.zeros_like(self.W).index_add_(0, wk, vk); cnt = torch.bincount(wk, minlength=self.W.size(0)).float()
                lrk = lr / (1 + self.wins / TAU) if self.mat else torch.full_like(cnt, lr)                       # maturation: old categories learn less
                self.W = F.normalize(self.W + lrk[:, None] * (acc - cnt[:, None] * self.W) / cnt.clamp_min(1)[:, None], dim=1); self.wins += cnt
        if self.codev == "siminh": S = (self.W @ self.W.T).clamp_min(0); S.fill_diagonal_(0); self.S = S / S.sum(1, keepdim=True).clamp_min(1e-6)
        return self

    @torch.no_grad()
    def code(self, V):
        sim = V @ self.W.T
        if self.codev == "divnorm": r = sim.clamp_min(0) ** 2; return r / (0.1 ** 2 + r.sum(-1, keepdim=True))
        if self.codev == "topk":
            k = max(1, int(0.05 * sim.size(-1))); thr = sim.topk(k, dim=-1)[0][..., -1:]; return torch.where(sim >= thr, sim.clamp_min(0), torch.zeros_like(sim))
        d = (2 - 2 * sim).clamp_min(0).sqrt(); a = (d.mean(-1, keepdim=True) - d).clamp_min(0)
        if self.codev == "siminh": a = (a - a @ self.S.T).clamp_min(0)                                    # similar categories inhibit each other
        return a


def cconv(a, b):                                       # circular convolution (HRR binding), dimension = last axis
    import torch.fft as tfft; n = a.size(-1); return tfft.irfft(tfft.rfft(a) * tfft.rfft(b), n=n)


PERM = None
def pairs_vsa(T):                                        # [N,8,8,D] -> [N,8,8,8,D]: part (*) permuted neighbour  (ordered, multiplicative binding)
    global PERM
    N, g, _, d = T.shape
    if PERM is None: PERM = torch.randperm(d, generator=torch.Generator().manual_seed(7)).to(dev)
    Tp = F.pad(T.permute(0, 3, 1, 2), (1, 1, 1, 1)).permute(0, 2, 3, 1); out = []
    for dy, dx in R.OFFS: out.append(cconv(T, Tp[:, 1 + dy:1 + dy + g, 1 + dx:1 + dx + g][..., PERM]))
    return F.normalize(torch.stack(out, 3), dim=-1)


def vectors(T, kind):
    return T if kind == "part" else (R.pairs(T) if kind == "rel" else pairs_vsa(T))


def pooled(mem, X, kind, bs=500):
    bs = max(20, int(bs * 1024 / max(1024, mem.W.size(0)) / (8 if kind != "part" else 1)))
    out = []
    for s in range(0, len(X), bs):
        c = mem.code(vectors(X[s:s + bs], kind))
        if kind != "part": c = c.mean(3)
        out.append(F.adaptive_avg_pool2d(c.permute(0, 3, 1, 2), 2).reshape(c.size(0), -1))
    return torch.cat(out)


def sample_v(X, kind, n=200000):
    if kind == "rel": return R.sample(X, "rel", n)
    g = torch.Generator().manual_seed(1)
    if kind == "part": V = X.reshape(-1, X.size(-1))
    else: idx = torch.randperm(len(X), generator=g)[:n // 512 + 1].to(dev); V = pairs_vsa(X[idx]).reshape(-1, X.size(-1))
    return V[torch.randperm(len(V), generator=g)[:n].to(dev)]


def attend(T, kind, keymem=None, bs=500):                # unsupervised self-attention inside each image
    out = []
    for s in range(0, len(T), bs):
        t = T[s:s + bs]; n, g, _, d = t.shape; x = t.reshape(n, g * g, d)
        if kind in ("fw_hebb", "fw_delta"):                                     # per-image fast-weight memory S (d x M), keys = memory codes
            k = F.normalize(keymem.code(x), dim=-1); S = torch.zeros(n, d, k.size(-1), device=dev)
            for i in range(g * g):                                               # write tokens one by one (raster order)
                ki, vi = k[:, i], x[:, i]
                err = vi - (torch.einsum("ndm,nm->nd", S, ki) if kind == "fw_delta" else 0)   # delta rule: write only what is not yet stored
                S = S + torch.einsum("nd,nm->ndm", err, ki)
            ctx = torch.einsum("ndm,nlm->nld", S, k) - (x if kind == "fw_hebb" else 0)        # read every token's context (Hebbian: remove self)
        elif kind == "hopfield":
            k = F.normalize(keymem.code(x), dim=-1); sc = BETA * k @ k.transpose(1, 2)
            sc = sc.masked_fill(torch.eye(g * g, dtype=torch.bool, device=dev)[None], -1e9); ctx = torch.softmax(sc, -1) @ x
        else:                                            # mean of the 8 neighbours
            p = F.pad(t.permute(0, 3, 1, 2), (1, 1, 1, 1)); ctx = (F.avg_pool2d(p, 3, 1) * 9 - t.permute(0, 3, 1, 2)) / 8
            ctx = ctx.permute(0, 2, 3, 1).reshape(n, g * g, d)
        out.append(F.normalize(x + ctx, dim=-1).reshape(n, g, g, d))
    return torch.cat(out)


def _solve(A, B):
    return torch.linalg.solve(A, B) if hasattr(torch, "linalg") and hasattr(torch.linalg, "solve") else torch.solve(B, A)[0]


def ridge_logits(Ftr, ytr, Fte, ncls=10):                 # read-out trained on 80 % of the training set; returns held-out (20 %) and test scores
    Ftr = Ftr.double(); mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6; A = (Ftr - mu) / sd; B = (Fte.double() - mu) / sd
    Y = F.one_hot(torch.tensor(ytr, device=dev), ncls).double() * 2 - 1
    n = len(A); perm = torch.randperm(n, generator=torch.Generator().manual_seed(0)).to(dev); tr, va = perm[:int(.8 * n)], perm[int(.8 * n):]
    At = A[tr]; G = At @ At.T if At.size(1) > At.size(0) else At.T @ At; best = None
    for lam in (1., 10., 100., 1e3, 1e4, 1e5):
        I = torch.eye(G.size(0), device=dev, dtype=G.dtype)
        W = At.T @ _solve(G + lam * I, Y[tr]) if At.size(1) > At.size(0) else _solve(G + lam * I, At.T @ Y[tr])
        a = float(((A[va] @ W).argmax(1) == torch.tensor(ytr, device=dev)[va]).float().mean())
        if best is None or a > best[0]: best = (a, W)
    W = best[1]; return (A[va] @ W).float(), (B @ W).float(), va.cpu().numpy()


LOGITS = []                                               # (name, held-out scores, test scores) of every variant, for the weighted combination


def evaluate(Ttr, ytr, Tte, yte, M, seed=0, relkind="rel", name=None, **kw):
    F_ = []
    for kind in ("part", relkind):
        mem = Mem(M, "art", seed=seed, **kw).fit(sample_v(Ttr, kind)); F_.append((pooled(mem, Ttr, kind), pooled(mem, Tte, kind), mem))
    acc = ridge(torch.cat([F_[0][0], F_[1][0]], 1), ytr, torch.cat([F_[0][1], F_[1][1]], 1), yte)[0]
    if name: LOGITS.append((name,) + ridge_logits(torch.cat([F_[0][0], F_[1][0]], 1), ytr, torch.cat([F_[0][1], F_[1][1]], 1)))
    return acc, [f[2].W.size(0) for f in F_], [round(getattr(f[2], "rho", 0), 2) for f in F_]


def run_ablation(n_tr, n_te, M):
    Xtr, ytr, Xte, yte = subset(n_tr, n_te); Ttr, Tte = R.make_tokens(Xtr, Xte)
    rows = [("base: ART, triangle code", {}), ("+ maturation (neurogenesis)", dict(maturation=True)), ("+ adaptive vigilance (thalamus)", dict(adaptive=True)),
            ("code: divisive normalisation", dict(code="divnorm")), ("code: top-5% (mushroom body)", dict(code="topk")), ("code: similarity-scaled inhibition", dict(code="siminh")),
            ("+ maturation + adaptive vigilance", dict(maturation=True, adaptive=True)),
            ("+ surprise-scaled learning (3-factor)", dict(surprise=True)),
            ("relations by VSA binding (not concat)", dict(relkind="relvsa"))]
    print(f"  {'variant':42s} {'acc':>6s}  categories (parts, relations)  final vigilance")
    for name, kw in rows:
        t = time.time(); a, n, r = evaluate(Ttr, ytr, Tte, yte, M, name=name, **kw); print(f"  {name:42s} {a:6.3f}  {str(n):30s} {r}  ({time.time()-t:.0f}s)", flush=True)
    keymem = Mem(M, "art").fit(R.sample(Ttr, "part"))
    for name, kind in (("attention: Hopfield, memory keys", "hopfield"), ("attention: fast weights, Hebbian", "fw_hebb"),
                       ("attention: fast weights, delta rule", "fw_delta"), ("attention: neighbours (control)", "neigh")):
        t = time.time(); Atr, Ate = attend(Ttr, kind, keymem), attend(Tte, kind, keymem); a, n, r = evaluate(Atr, ytr, Ate, yte, M, name=name)
        print(f"  {name:42s} {a:6.3f}  {str(n):30s} {r}  ({time.time()-t:.0f}s)", flush=True)
    combine(ytr, yte)


def combine(ytr, yte):
    """Weighted summation of all methods at the read-out (labels only here). Scores of every variant come from read-outs
    trained on 80 % of the training images; the combination weights are fitted on the other 20 % (held out), then applied to the test set."""
    names = [l[0] for l in LOGITS]; va = LOGITS[0][3]; yva = torch.tensor(ytr[va], device=dev); yt = torch.tensor(yte, device=dev)
    z = lambda s: (s - s.mean(1, keepdim=True)) / (s.std(1, keepdim=True) + 1e-6)
    Sva = torch.stack([z(l[1]) for l in LOGITS]); Ste = torch.stack([z(l[2]) for l in LOGITS])           # [V, n, 10]
    acc = lambda S: float((S.argmax(1) == yt).float().mean())
    single = [acc(Ste[i]) for i in range(len(names))]; best = int(np.argmax([float((Sva[i].argmax(1) == yva).float().mean()) for i in range(len(names))]))
    print(f"\n  weighted summation of {len(names)} methods (read-out level):")
    print(f"    best single method (chosen on held-out data): {names[best]}  test {single[best]:.3f}")
    print(f"    equal-weight sum of all methods:               test {acc(Ste.mean(0)):.3f}")
    w = torch.ones(len(names), device=dev) / len(names)                                                    # non-negative weights, softmax-like fit on held-out data
    for it in range(300):
        P = torch.softmax(torch.einsum("v,vnk->nk", w, Sva) * 3, 1); g = torch.einsum("vnk,nk->v", Sva, F.one_hot(yva, 10).float() - P) / len(yva)
        w = (w + 0.5 * g).clamp_min(0) + 1e-8; w = w / w.sum()
    print(f"    learned weighted sum (weights fitted on held-out): test {acc(torch.einsum('v,vnk->nk', w, Ste)):.3f}")
    for i in torch.argsort(w, descending=True)[:6].tolist(): print(f"      weight {float(w[i]):.2f}  {names[i]}")


def run_continual(n_tr, n_te, M):
    Xtr, ytr, Xte, yte = subset(n_tr, n_te); Ttr, Tte = R.make_tokens(Xtr, Xte); ix = lambda a: torch.tensor(a, device=dev)
    A_tr, B_tr = np.where(ytr < 5)[0], np.where(ytr >= 5)[0]; A_te, B_te = np.where(yte < 5)[0], np.where(yte >= 5)[0]
    def acc(mem, tr, te):
        return ridge(pooled(mem, Ttr[ix(tr)], "rel"), ytr[tr] % 5, pooled(mem, Tte[ix(te)], "rel"), yte[te] % 5, ncls=5)[0]
    def fit_readout(mem, tr):                            # ridge read-out trained once, then kept FIXED (like a downstream area)
        nc = mem.W.size(0) * 4                           # only the categories that existed when the read-out was trained (new ones are appended)
        Fa = pooled(mem, Ttr[ix(tr)], "rel")[:, :nc].double(); mu, sd = Fa.mean(0), Fa.std(0) + 1e-6; A = (Fa - mu) / sd
        Y = F.one_hot(torch.tensor(ytr[tr] % 5, device=dev), 5).double() * 2 - 1; lam = 100.0
        Wr = torch.solve(A.T @ Y, A.T @ A + lam * torch.eye(A.size(1), device=dev, dtype=A.dtype))[0] if not (hasattr(torch, "linalg") and hasattr(torch.linalg, "solve")) else torch.linalg.solve(A.T @ A + lam * torch.eye(A.size(1), device=dev, dtype=A.dtype), A.T @ Y)
        return lambda m, te: float(((((pooled(m, Tte[ix(te)], "rel")[:, :nc].double() - mu) / sd) @ Wr).argmax(1).cpu().numpy() == yte[te] % 5).mean())
    VA, VB = R.sample(Ttr[ix(A_tr)], "rel"), R.sample(Ttr[ix(B_tr)], "rel")
    print(f"  relation memory M={M}; phase A = classes 0-4 (ART may use M/2), phase B = 5-9 (ART may grow to M); no labels\n  {'memory':26s} {'A after A':>10s} {'A after B':>10s} {'forgetting':>11s} {'B after B':>10s} {'categories':>11s} {'frozen A':>9s} {'->after B':>9s} {'drift':>8s}")
    for name, mode, kw, rep in (("ART", "art", {}, False), ("ART + maturation", "art", dict(maturation=True), False),
                                ("k-means", "kmeans", {}, False), ("k-means + replay", "kmeans", {}, True), ("ART + maturation + replay", "art", dict(maturation=True), True)):
        mem = Mem(M // 2 if mode == "art" else M, mode, **kw).fit(VA); a1 = acc(mem, A_tr, A_te); nA = mem.W.size(0)   # ART keeps room for new categories
        frozen = fit_readout(mem, A_tr); f1 = frozen(mem, A_te)
        mem.M = M; mem.fit(VB, cont=True, replay=mem.W.clone() if rep else None); a2 = acc(mem, A_tr, A_te); b2 = acc(mem, B_tr, B_te); f2 = frozen(mem, A_te)
        print(f"  {name:26s} {a1:10.3f} {a2:10.3f} {a1 - a2:+11.3f} {b2:10.3f} {str(nA) + '->' + str(mem.W.size(0)):>11s} {f1:9.3f} {f2:9.3f} {f1 - f2:+8.3f}", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]; a = [int(v) for v in sys.argv[2:]]
    print(f"device {dev} | torch {torch.__version__} | relmem3 {mode} {a} | vigilance {R.RHO}, maturation tau {TAU}, target new {TARGET_NEW}, attention beta {BETA}", flush=True); t = time.time()
    if mode == "ablation": run_ablation(*(a + [10000, 2000, 1024][len(a):]))
    elif mode == "continual": run_continual(*(a + [20000, 5000, 1024][len(a):]))
    print(f"  total {time.time()-t:.0f}s", flush=True)

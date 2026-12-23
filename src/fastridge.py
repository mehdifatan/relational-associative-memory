"""Same ridge read-out as gabor_items.ridge (standardise with the training set, lambda chosen on its last 10 %, refit on all), but for many read-outs at once on CPU:
one pass over the data builds one matrix X'X; every layer / combination / number of labels is a sub-block of it, solved by Cholesky (no eigen-decomposition)."""
import time, numpy as np, torch
LAMS = [1e-2, 1e-1, 1, 10, 100, 1e3, 1e4]
@torch.no_grad()
def multi_ridge(P, ytr, Q, yte, sets, tasks, ncls=10, rows=4096, log=print):
    """P, Q: lists of [n, d_i] feature blocks (train, test). sets: {name: list of block indices}. tasks: {name: (n_used, 'test' or end)}:
    train on the first n_used images; score on the test set, or on training images n_used..end. Returns {(set, task): (accuracy, dims)}"""
    ytr, yte = torch.as_tensor(np.asarray(ytr)).long(), torch.as_tensor(np.asarray(yte)).long(); n = len(ytr); off = np.cumsum([0] + [p.size(1) for p in P]); D = int(off[-1]); t0 = time.time()
    row = lambda X, i, j: torch.cat([x[i:j].float() for x in X], 1)
    m = torch.zeros(D, dtype=torch.double); v = torch.zeros(D, dtype=torch.double)
    for i in range(0, n, rows): x = row(P, i, min(n, i + rows)); m += x.sum(0).double(); v += (x * x).sum(0).double()
    m /= n; s = (v / n - m ** 2).clamp_min(0).sqrt(); s[s < 1e-6] = 1.0; m, s = m.float(), s.float(); Z = lambda X, i, j: row(X, i, j).sub_(m).div_(s)
    Y = torch.full((n, ncls), -1.0); Y[torch.arange(n), ytr] = 1.0
    st = {}                                                      # mean and sd of each task's own training images
    for t, (k, _) in tasks.items():
        a1 = torch.zeros(D, dtype=torch.double); a2 = torch.zeros(D, dtype=torch.double)
        for i in range(0, k, rows): x = Z(P, i, min(k, i + rows)); a1 += x.sum(0).double(); a2 += (x * x).sum(0).double()
        mu = a1 / k; st[t] = (mu.float(), ((a2 / k - mu ** 2).clamp_min(0) * k / (k - 1)).sqrt().float())
    G = torch.zeros(D, D); B = torch.zeros(D, ncls); S = torch.zeros(D); lam = {}; W = {}; res = {}; pos = 0
    def system(t, idx, nn):                                      # X'X and X'Y of the first nn images, standardised as task t requires
        mu, sd = st[t][0][idx], st[t][1][idx]; g = (G[idx][:, idx] if len(idx) < D else G.clone()); u = S[idx]
        g -= torch.outer(u, mu); g -= torch.outer(mu, u); g += nn * torch.outer(mu, mu); g /= sd[:, None]; g /= sd[None, :]
        return g, (B[idx] - mu[:, None] * Y[:nn].sum(0)[None]) / sd[:, None]
    def solve(g, b, L):
        d = g.diagonal().clone(); g.diagonal().add_(L); c, info = torch.linalg.cholesky_ex(g); g.diagonal().copy_(d)
        return None if int(info) else torch.cholesky_solve(b, c)
    def hits(Ws, X, y, i0, i1, t):                               # Ws: list of (idx, W)
        h = [0] * len(Ws); mu, sd = st[t]
        for i in range(i0, i1, rows):
            j = min(i1, i + rows); x = Z(X, i, j)
            for q, (idx, w) in enumerate(Ws): h[q] += int((((x[:, idx] - mu[idx]) / sd[idx]) @ w).argmax(1).eq(y[i:j]).sum())
        return h
    keep = lambda t, name: torch.cat([torch.arange(off[b], off[b + 1]) for b in sets[name]])[lambda_mask(t, name)]
    def lambda_mask(t, name): return st[t][1][torch.cat([torch.arange(off[b], off[b + 1]) for b in sets[name]])] > 1e-5
    cuts = sorted({int(0.9 * k) for k, _ in tasks.values()} | {k for k, _ in tasks.values()})
    for cut in cuts:
        while pos < cut:
            j = min(cut, pos + rows); x = Z(P, pos, j); G.addmm_(x.t(), x); B.addmm_(x.t(), Y[pos:j]); S += x.sum(0); pos = j
        for t, (k, end) in tasks.items():
            if cut == int(0.9 * k):
                c, lab = [], []
                for name in sets:
                    idx = keep(t, name); g, b = system(t, idx, cut)
                    for L in LAMS:
                        w = solve(g, b, L * cut / 100)
                        if w is not None: c.append((idx, w)); lab.append((name, L))
                    del g
                best = {}
                for h, (name, L) in zip(hits(c, P, ytr, cut, k, t), lab):
                    if name not in best or h > best[name][0]: best[name] = (h, L)
                lam.update({(name, t): best[name][1] for name in best}); del c
            if cut == k:
                c = []
                for name in sets:
                    idx = keep(t, name); g, b = system(t, idx, k); L = lam[(name, t)]; w = solve(g, b, L * int(0.9 * k) / 100)
                    while w is None: L *= 10; w = solve(g, b, L * int(0.9 * k) / 100)
                    c.append((idx, w)); del g
                h = hits(c, Q, yte, 0, len(yte), t) if end == "test" else hits(c, P, ytr, k, end, t); tot = len(yte) if end == "test" else end - k
                for name, hh, (idx, _) in zip(sets, h, c): res[(name, t)] = (hh / tot, len(idx))
        log(f"   read-out: {cut} images done ({(time.time() - t0) / 60:.1f} min)")
    return res

"""Fixed Gabor features + our label-free items, scored with one linear readout.

Front end (fixed, no learning): colour-opponent channels (L, R-G, B-Y) -> Gabor energy at 3 frequencies x 8 orientations
over 180 deg (2 phases combined) on each channel = 72 maps, pooled to a GRID x GRID array of locations (default 8 x 8).

Items (all learned without labels, all fed to the same ridge readout as extra features):
  global_mb   mushroom-body-style random projection as in BioPlasticNet: N_KC units, each summing FAN_IN random values of
              the flattened map, k-winners-take-all (5 %), homeostatic thresholds
  local_mb    fly-like mushroom body at every location: the 72 channels of a location act as glomeruli; K units per location,
              ~7 random excitatory inputs each, graded global (APL-like) inhibition adapted to keep ~5 % active, per-unit
              thresholds; pooled over 2 x 2 image regions
  relmem      relational associative memory: ART memories of PARTS (one location's channel vector) and RELATIONS (a location
              paired with each of its 8 neighbours), vigilance 0.3, maturation lr/(1 + wins/10); triangle code pooled 2 x 2
  controls    random ReLU features of the same size as each item (is the gain more than extra capacity?)

usage:  python gabor_items.py cifar10 [--n-train 50000] [--seed 0] [--data-dir ./data]
        python gabor_items.py DATA.npz|FOLDER|ZIP        (class_1..class_5 symmetry data, grey images)
Writes gabor_items_<dataset>_seed<seed>.csv. Runs on CPU (slow for full CIFAR-10) or GPU.
"""
import os, re, io, sys, csv, glob, math, time, zipfile, argparse, gc
import numpy as np, torch, torch.nn.functional as F, warnings
warnings.filterwarnings("ignore", message="torch.meshgrid")

def _eigh(A):                                                  # works on old (1.7) and new torch
    return torch.linalg.eigh(A) if hasattr(torch, "linalg") and hasattr(torch.linalg, "eigh") else torch.symeig(A, eigenvectors=True)
def _solve(A, B):
    return torch.linalg.solve(A, B) if hasattr(torch, "linalg") and hasattr(torch.linalg, "solve") else torch.solve(B, A)[0]

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------ data
def load_cifar10(data_dir):
    """CIFAR-10 without torchvision (avoids torch/torchvision version clashes on Kaggle)"""
    import pickle, tarfile, urllib.request
    root = os.path.join(data_dir, "cifar-10-batches-py"); os.makedirs(data_dir, exist_ok=True)
    if not os.path.isdir(root):
        tgz = os.path.join(data_dir, "cifar-10-python.tar.gz")
        if not os.path.exists(tgz): urllib.request.urlretrieve("https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz", tgz)
        tarfile.open(tgz).extractall(data_dir)
    def rd(names):
        X, y = [], []
        for n in names:
            with open(os.path.join(root, n), "rb") as f: d = pickle.load(f, encoding="latin1")
            X.append(d["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)); y += d["labels"]
        return np.concatenate(X), np.array(y)
    Xtr, ytr = rd([f"data_batch_{i}" for i in range(1, 6)]); Xte, yte = rd(["test_batch"])
    return Xtr, ytr, Xte, yte


def load_data(name, data_dir, n_train, n_test, seed):
    if name.lower() == "cifar10":
        Xtr, ytr, Xte, yte = load_cifar10(data_dir)
        rng = np.random.default_rng(seed); i = rng.permutation(len(Xtr))[:n_train]; j = rng.permutation(len(Xte))[:n_test]
        f = lambda X: torch.tensor(X).permute(0, 3, 1, 2).float() / 255.0
        return f(Xtr[i]), ytr[i], f(Xte[j]), yte[j], 10
    from PIL import Image                                         # symmetry data: grey images in class_k folders or an npz
    if name.endswith(".npz"):
        z = np.load(name); X = z["X"].astype(np.float32); X = X / 255.0 if X.max() > 1 else X; y = z["y"].astype(int)
    else:
        items = []
        if zipfile.is_zipfile(name):
            zf = zipfile.ZipFile(name)
            items = [(n, lambda n=n: Image.open(io.BytesIO(zf.read(n)))) for n in sorted(zf.namelist()) if n.lower().endswith(".png") and re.search(r"class_(\d+)", n)]
        else:
            items = [(n, lambda n=n: Image.open(n)) for n in sorted(glob.glob(os.path.join(name, "**", "*.png"), recursive=True)) if re.search(r"class_(\d+)", n)]
        X = np.stack([np.asarray(f().convert("L").resize((64, 64)), dtype=np.float32) / 255.0 for _, f in items])
        y = np.array([int(re.search(r"class_(\d+)", n).group(1)) for n, _ in items])
    y = np.searchsorted(np.unique(y), y); rng = np.random.default_rng(seed); p = rng.permutation(len(y)); k = int(0.8 * len(y))
    Xt = torch.tensor(X).unsqueeze(1).repeat(1, 3, 1, 1)
    return Xt[p[:k]], y[p[:k]], Xt[p[k:]], y[p[k:]], int(y.max()) + 1


# ------------------------------------------------------------------ front end
def gabor_bank(n_freqs=3, n_oris=8, fmin=0.06, fmax=0.40):
    R, I = [], []
    for k in range(n_freqs):
        f = fmin * (fmax / fmin) ** (k / max(1, n_freqs - 1)); sig = 0.56 / f; sz = int(min(31, 2 * math.ceil(2.5 * sig) + 1))
        a = torch.arange(sz, dtype=torch.float32) - sz // 2; Y, X = torch.meshgrid(a, a); G = torch.exp(-(X ** 2 + Y ** 2) / (2 * sig ** 2))
        bank_r, bank_i = [], []
        for o in range(n_oris):
            t = o * math.pi / n_oris; xp = X * math.cos(t) + Y * math.sin(t)
            r = G * torch.cos(2 * math.pi * f * xp); r = r - r.mean() * G / G.mean(); i = G * torch.sin(2 * math.pi * f * xp)
            bank_r.append(r / r.abs().sum()); bank_i.append(i / i.abs().sum())
        R.append(torch.stack(bank_r)[:, None]); I.append(torch.stack(bank_i)[:, None])
    return R, I


@torch.no_grad()
def gabor_maps(X, grid, bs=500, n_freqs=3, fmin=0.06, fmax=0.40, dtype=torch.float32):
    """[N,3,H,W] in [0,1] -> [N, 72, grid, grid] (channel order: opponent channel x frequency x orientation)"""
    R, I = gabor_bank(n_freqs, 8, fmin, fmax); out = []
    for s in range(0, len(X), bs):
        x = X[s:s + bs].to(dev); r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        opp = torch.cat([(r + g + b) / 3, r - g, b - (r + g) / 2], 1)
        maps = []
        for c in range(3):
            xc = opp[:, c:c + 1]
            for Rk, Ik in zip(R, I):
                p = Rk.size(-1) // 2; xp = F.pad(xc, (p, p, p, p), mode="reflect")
                maps.append(torch.sqrt(F.conv2d(xp, Rk.to(dev)) ** 2 + F.conv2d(xp, Ik.to(dev)) ** 2 + 1e-8))
        out.append(F.adaptive_avg_pool2d(torch.cat(maps, 1), grid).to(dtype).cpu())   # half: halves host memory
    return torch.cat(out)


# ------------------------------------------------------------------ items
class GlobalMB:
    def __init__(self, d_in, n_kc=2000, fan_in=20, sparsity=0.05, seed=0):
        g = torch.Generator().manual_seed(seed); self.k = max(1, int(round(sparsity * n_kc))); self.s = sparsity
        self.idx = torch.stack([torch.randperm(d_in, generator=g)[:fan_in] for _ in range(n_kc)]).to(dev)
        self.w = (torch.rand(n_kc, fan_in, generator=g) + 0.5).to(dev); self.theta = torch.zeros(n_kc, device=dev)
    def __call__(self, r, update):
        r = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-6); a = (r[:, self.idx] * self.w).sum(-1)
        z = (a - a.mean(1, keepdim=True)) / (a.std(1, keepdim=True) + 1e-6) - self.theta
        mask = z >= z.topk(self.k, 1).values[:, -1:]
        if update: self.theta += 1e-3 * (mask.float().mean(0) - self.s) / self.s
        return mask.float() * z.clamp_min(0)


class LocalMB:
    def __init__(self, C, n_kc=1024, fan_in=7, sparsity=0.05, seed=0, l2=False):
        g = torch.Generator().manual_seed(seed + 7); W = torch.zeros(n_kc, C)
        idx = torch.stack([torch.randperm(C, generator=g)[:fan_in] for _ in range(n_kc)])
        W.scatter_(1, idx, torch.rand(n_kc, fan_in, generator=g) + 0.5); self.W = W.to(dev)
        self.theta = torch.zeros(n_kc, device=dev); self.gain = torch.ones(1, device=dev); self.s = sparsity
        self.mu = None; self.sd = None; self.l2 = l2; self.stat = [0.0, 0.0, 0.0, 0]   # active fraction, max/mean of active outputs, batches
    def __call__(self, M, update):                               # M: [B, C, G, G]
        if self.mu is None: self.mu, self.sd = M.mean((0, 2, 3)), M.std((0, 2, 3)) + 1e-6
        u = ((M - self.mu[:, None, None]) / self.sd[:, None, None]).clamp_min(0).permute(0, 2, 3, 1)
        d = u @ self.W.t(); y = (d - self.gain * d.mean((1, 2, 3), keepdim=True) - self.theta).clamp_min(0)
        if update:
            a = (y > 0).float(); self.gain = (self.gain + 1e-2 * (a.mean() - self.s) / self.s).clamp(0, 20)
            self.theta += 1e-2 * (a.mean((0, 1, 2)) - self.s) / self.s
        else:                                                    # activity statistics on coded images
            a = y > 0; self.stat[0] += float(a.float().mean())
            if a.any(): self.stat[1] += float(y.max() / y[a].mean())
            self.stat[3] += 1
        if self.l2: y = y / (y.norm(dim=-1, keepdim=True) + 1e-6)   # divisive (L2) normalisation over the cells at each location
        return F.adaptive_avg_pool2d(y.permute(0, 3, 1, 2), 2).reshape(len(M), -1)


class RelMem:
    def __init__(self, D, mp=256, mr=512, rho=0.3, lr=0.05, tau=10.0, n_sample=2048, seed=0, recruit=0.05, decor=0.0):
        self.Wp = torch.zeros(mp, D, device=dev); self.Wr = torch.zeros(mr, 2 * D, device=dev); self.n = [0, 0]
        self.wp = torch.zeros(mp, device=dev); self.wr = torch.zeros(mr, device=dev); self.rho, self.lr, self.tau, self.ns, self.recruit = rho, lr, tau, n_sample, recruit
        self.decor = decor                                      # anti-Hebbian push between similar prototypes, per update
        self.g = torch.Generator().manual_seed(seed); self.mu = None; self.sd = None; self.white = None
    def tokens(self, M):
        T = M.permute(0, 2, 3, 1)
        if self.mu is None: self.mu, self.sd = T.reshape(-1, T.size(-1)).mean(0), T.reshape(-1, T.size(-1)).std(0) + 1e-6
        Z = (T - self.mu) / self.sd
        if self.white is not None: Z = Z @ self.white            # optional ZCA whitening of the channel vector
        return F.normalize(Z, dim=-1)
    @staticmethod
    def pairs(T):
        G = T.size(1); Tp = F.pad(T.permute(0, 3, 1, 2), (1, 1, 1, 1), mode="replicate").permute(0, 2, 3, 1)
        nb = [Tp[:, 1 + dy:1 + dy + G, 1 + dx:1 + dx + G] for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)]
        return F.normalize(torch.cat([T.unsqueeze(3).expand(-1, -1, -1, 8, -1), torch.stack(nb, 3)], -1), dim=-1)
    def art(self, V, W, wins, k):
        V = V.reshape(-1, V.size(-1)); V = V[torch.randperm(len(V), generator=self.g)[:self.ns].to(dev)]; n = self.n[k]
        if n == 0: W[0] = V[0]; n = 1
        best, win = (V @ W[:n].t()).max(1); fail = torch.nonzero(best < self.rho).squeeze(1); room = len(W) - n
        if fail.numel() and room > 0:
            pick = fail[torch.randperm(fail.numel(), generator=self.g)[:min(room, max(1, int(fail.numel() * self.recruit)))].to(dev)]
            W[n:n + len(pick)] = V[pick]; n += len(pick); best, win = (V @ W[:n].t()).max(1)
        keep = best >= self.rho; v, w = V[keep], win[keep]
        acc = torch.zeros_like(W[:n]).index_add_(0, w, v); cnt = torch.bincount(w, minlength=n).float()
        W[:n] = F.normalize(W[:n] + ((self.lr / (1 + wins[:n] / self.tau)) * (cnt > 0).float())[:, None] * (acc / cnt.clamp_min(1)[:, None] - W[:n]), dim=1)
        wins[:n] += cnt; self.n[k] = n
        if self.decor > 0 and n > 1:                            # lateral anti-Hebbian decorrelation: similar prototypes push apart
            Wn = W[:n]; Gm = Wn @ Wn.t() - torch.eye(n, device=Wn.device); W[:n] = F.normalize(Wn - (self.decor / n) * (Gm @ Wn), dim=1)
    @staticmethod
    def code(V, W, n):
        d = (2 - 2 * (V @ W[:n].t())).clamp_min(0).sqrt(); return F.pad((d.mean(-1, keepdim=True) - d).clamp_min(0), (0, len(W) - n))
    def __call__(self, M, update):
        T = self.tokens(M); P = self.pairs(T)
        if update: self.art(T, self.Wp, self.wp, 0); self.art(P, self.Wr, self.wr, 1)
        pool = lambda c: F.adaptive_avg_pool2d(c.permute(0, 3, 1, 2), 2).reshape(len(M), -1)
        return torch.cat([pool(self.code(T, self.Wp, self.n[0])), pool(self.code(P, self.Wr, self.n[1]).mean(3))], 1)


class LearnedLocalMB(LocalMB):
    """local mushroom body whose Kenyon-cell input weights learn: active cells move their (fan-in-masked) weights toward
       the inputs they responded to (competitive Hebbian), then similar cells push apart (anti-Hebbian decorrelation).
       Weights stay positive, on their 7 inputs, and keep their length."""
    def __init__(self, C, n_kc=1024, fan_in=7, sparsity=0.05, seed=0, lr=0.02, decor=0.0):
        super().__init__(C, n_kc, fan_in, sparsity, seed); self.mask = (self.W > 0).float(); self.norm0 = self.W.norm(dim=1, keepdim=True)
        self.lr, self.decor = lr, decor
    def __call__(self, M, update):
        if self.mu is None: self.mu, self.sd = M.mean((0, 2, 3)), M.std((0, 2, 3)) + 1e-6
        u = ((M - self.mu[:, None, None]) / self.sd[:, None, None]).clamp_min(0).permute(0, 2, 3, 1)
        d = u @ self.W.t(); y = (d - self.gain * d.mean((1, 2, 3), keepdim=True) - self.theta).clamp_min(0)
        if update:
            a = (y > 0).float(); self.gain = (self.gain + 1e-2 * (a.mean() - self.s) / self.s).clamp(0, 20)
            self.theta += 1e-2 * (a.mean((0, 1, 2)) - self.s) / self.s
            X = u.reshape(-1, u.size(-1)); Y = y.reshape(-1, y.size(-1)); w = Y.sum(0)
            target = (Y.t() @ X) / (w[:, None] + 1e-6)
            W = self.W + self.lr * (w > 0).float()[:, None] * (F.normalize(target * self.mask, dim=1) * self.norm0 - self.W)
            if self.decor > 0:
                Wn = F.normalize(W, dim=1); Gm = Wn @ Wn.t() - torch.eye(len(W), device=W.device)
                W = W - (self.decor / len(W)) * (Gm @ W)
            W = (W.clamp_min(0) * self.mask); self.W = F.normalize(W, dim=1) * self.norm0
        return F.adaptive_avg_pool2d(y.permute(0, 3, 1, 2), 2).reshape(len(M), -1)


def train_then_code(item, Mtr, Msets):
    """one unsupervised pass over all training maps, then codes only for the given map sets"""
    perm = torch.randperm(len(Mtr), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        for s in range(0, len(perm), 64): item(Mtr[perm[s:s + 64]].to(dev), True)
        return [torch.cat([item(M[s:s + 256].to(dev), False).cpu() for s in range(0, len(M), 256)]) for M in Msets]


def few_shot_eval(Ftr, ytr_, Fte, yte_, ncls, mu, sd):
    """nearest class mean (cosine) and ridge with lambda chosen by 5-fold CV on the few labelled images"""
    Xtr = ((Ftr - mu) / sd).to(dev); Xte = ((Fte - mu) / sd).to(dev); y = torch.as_tensor(ytr_, device=dev); yt = torch.as_tensor(yte_, device=dev)
    C_ = torch.stack([F.normalize(Xtr[y == c].mean(0), dim=0) for c in range(ncls)])
    ncm = float(((F.normalize(Xte, dim=1) @ C_.t()).argmax(1) == yt).float().mean())
    Y = F.one_hot(y.long(), ncls).float() * 2 - 1; n = len(Xtr); folds = torch.arange(n, device=dev) % 5
    best = None
    for lam in [1e-1, 1, 10, 100, 1e3, 1e4]:
        acc = 0
        for f in range(5):
            tr, va = folds != f, folds == f; A = Xtr[tr]
            W = A.t() @ _solve(A @ A.t() + lam * torch.eye(len(A), device=dev), Y[tr]); acc += float(((Xtr[va] @ W).argmax(1) == y[va]).float().sum())
        if best is None or acc > best[0]: best = (acc, lam)
    W = Xtr.t() @ _solve(Xtr @ Xtr.t() + best[1] * torch.eye(n, device=dev), Y)
    return ncm, float(((Xte @ W).argmax(1) == yt).float().mean())


def apply_item(item, Mtr, Mte, bs=256, flat=False):
    """one unsupervised pass over the training maps (update=True), then codes for all images"""
    src = (lambda M: M.reshape(len(M), -1)) if flat else (lambda M: M)
    perm = torch.randperm(len(Mtr), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        for s in range(0, len(perm), 64): item(src(Mtr[perm[s:s + 64]].to(dev)), True)
        code = lambda M: torch.cat([item(src(M[s:s + bs].to(dev)), False).cpu() for s in range(0, len(M), bs)])
        return code(Mtr), code(Mte)


def random_relu(Mtr, Mte, d, seed):
    A = Mtr.reshape(len(Mtr), -1); B_ = Mte.reshape(len(Mte), -1); mu, sd = A.mean(0), A.std(0) + 1e-6
    P = torch.randn(A.size(1), d, generator=torch.Generator().manual_seed(seed + 99)) / A.size(1) ** 0.5
    f = lambda X: torch.cat([torch.relu(((X[s:s + 2048] - mu) / sd).to(dev) @ P.to(dev)).cpu() for s in range(0, len(X), 2048)])
    return f(A), f(B_)


# ------------------------------------------------------------------ readout
def ridge(parts_tr, ytr, parts_te, yte, ncls):
    if sum(p[0].numel() for p in parts_tr) > 13000 and dev.type == "cuda":   # large read-outs: stream rows, keep only d x d on the GPU
        return _ridge_chunked(parts_tr, ytr, parts_te, yte, ncls)
    try:
        return _ridge(parts_tr, ytr, parts_te, yte, ncls, dev)
    except RuntimeError as e:                                   # GPU shared or full: same computation on CPU
        if "out of memory" not in str(e): raise
        print("    (GPU out of memory -> ridge on CPU)", flush=True); torch.cuda.empty_cache()
        return _ridge(parts_tr, ytr, parts_te, yte, ncls, torch.device("cpu"))


@torch.no_grad()
def _ridge_chunked(parts_tr, ytr, parts_te, yte, ncls, rows=4096):
    """same ridge (lambda chosen on the last 10 % of the training set, then refit on all of it), but the data stay in host memory
       and are streamed through the GPU in row blocks; only d x d matrices live on the GPU (float32)"""
    flat = lambda parts: [p.reshape(len(p), -1) for p in parts]
    Ptr, Pte = flat(parts_tr), flat(parts_te); n = len(Ptr[0]); nf = int(0.9 * n)
    blk = lambda P, i, j: torch.cat([p[i:j].to(dev).float() for p in P], 1)
    s1 = s2 = 0
    for i in range(0, n, rows):
        x = blk(Ptr, i, min(n, i + rows)).double(); s1 = s1 + x.sum(0); s2 = s2 + (x * x).sum(0)
    mu = s1 / n; sd = ((s2 / n - mu ** 2).clamp_min(0) * n / (n - 1)).sqrt(); keep = sd > 1e-6; mu, sd = mu[keep].float(), sd[keep].float()
    std = lambda x: (x[:, keep] - mu) / sd
    Yall = F.one_hot(torch.as_tensor(ytr).long(), ncls).float().to(dev) * 2 - 1; yall = torch.as_tensor(ytr).to(dev); d = int(keep.sum())
    A = torch.zeros(d, d, device=dev); B = torch.zeros(d, ncls, device=dev)
    for i in range(0, nf, rows):
        j = min(nf, i + rows); x = std(blk(Ptr, i, j)); A += x.t() @ x; B += x.t() @ Yall[i:j]
    ev, V = _eigh(A); tgt = V.t() @ B
    lams = [1e-2, 1e-1, 1, 10, 100, 1e3, 1e4]; Ws = [V @ (tgt / (ev + lam * nf / 100)[:, None]) for lam in lams]; del V, tgt
    hits = torch.zeros(len(lams), device=dev); Av = torch.zeros(d, d, device=dev); Bv = torch.zeros(d, ncls, device=dev)
    for i in range(nf, n, rows):
        j = min(n, i + rows); x = std(blk(Ptr, i, j)); Av += x.t() @ x; Bv += x.t() @ Yall[i:j]
        for k, W in enumerate(Ws): hits[k] += ((x @ W).argmax(1) == yall[i:j]).float().sum()
    lam = lams[int(hits.argmax())]; del Ws
    A += Av; B += Bv; del Av, Bv; A.diagonal().add_(lam * nf / 100)
    W = _solve(A, B); del A, B
    correct = 0
    for i in range(0, len(Pte[0]), rows):
        j = min(len(Pte[0]), i + rows); correct += int(((std(blk(Pte, i, j)) @ W).argmax(1).cpu().numpy() == yte[i:j]).sum())
    torch.cuda.empty_cache(); return correct / len(Pte[0]), d


def _ridge(parts_tr, ytr, parts_te, yte, ncls, dv):
    # built directly on the device and standardised in place: no extra copies in host RAM (Kaggle kills processes over ~30 GB)
    Xtr = torch.cat([p.reshape(len(p), -1).to(dv).float() for p in parts_tr], 1); Xte = torch.cat([p.reshape(len(p), -1).to(dv).float() for p in parts_te], 1)
    mu, sd = Xtr.mean(0), Xtr.std(0); keep = sd > 1e-6
    if not bool(keep.all()): Xtr, Xte, mu, sd = Xtr[:, keep], Xte[:, keep], mu[keep], sd[keep]
    Xtr.sub_(mu).div_(sd); Xte.sub_(mu).div_(sd)
    n = len(Xtr); nf = int(0.9 * n); Y = F.one_hot(torch.as_tensor(ytr).long(), ncls).float().to(dv) * 2 - 1; yt = torch.as_tensor(ytr).to(dv)
    dual = Xtr.size(1) > nf                                       # fewer samples than features: invert the n x n Gram matrix
    A = Xtr[:nf] @ Xtr[:nf].t() if dual else Xtr[:nf].t() @ Xtr[:nf]; ev, V = _eigh(A.double()); ev, V = ev.float(), V.float(); del A
    best = None; tgt = V.t() @ (Y[:nf] if dual else Xtr[:nf].t() @ Y[:nf])
    for lam in [1e-2, 1e-1, 1, 10, 100, 1e3, 1e4]:
        L = lam * nf / 100; Wl = V @ (tgt / (ev + L)[:, None]); W = Xtr[:nf].t() @ Wl if dual else Wl
        a = float(((Xtr[nf:] @ W).argmax(1) == yt[nf:]).float().mean())
        if best is None or a > best[0]: best = (a, lam)
    del V, ev, tgt; L = best[1] * nf / 100
    if dual: W = Xtr.t() @ _solve(Xtr @ Xtr.t() + L * torch.eye(n, device=dv), Y)
    else: W = _solve(Xtr.t() @ Xtr + L * torch.eye(Xtr.size(1), device=dv), Xtr.t() @ Y)
    acc = float(((Xte @ W).argmax(1).cpu().numpy() == yte).mean()); d = int(keep.sum())
    del Xtr, Xte, W
    if dv.type == "cuda": torch.cuda.empty_cache()
    return acc, d


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("--n-train", type=int, default=50000); ap.add_argument("--n-test", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--grid", type=int, default=8); ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--suite", default="items", choices=["items", "compact", "relctrl", "efficient", "learnctrl", "decor", "artdecor", "push", "scale", "mbfew", "mbsweep", "streams"], help="compact: equal-size tests of the relational memory code")
    ap.add_argument("--art-decors", default="0,2,4,8", help="artdecor suite: comma-separated decorrelation strengths for ART")
    ap.add_argument("--tag", default="", help="extra text in the output file name")
    ap.add_argument("--local-kc", type=int, default=1024); ap.add_argument("--quick", action="store_true", help="only base, local_mb and relmem with their controls")
    a = ap.parse_args(); torch.manual_seed(a.seed); t0 = time.time()
    Xtr, ytr, Xte, yte, ncls = load_data(a.data, a.data_dir, a.n_train, a.n_test, a.seed)
    if a.suite == "streams":
        return streams_suite(a, ytr, yte, ncls, os.path.splitext(os.path.basename(a.data.rstrip("/")))[0], t0, Xtr, Xte)
    Mtr, Mte = gabor_maps(Xtr, a.grid), gabor_maps(Xte, a.grid); C = Mtr.size(1)
    name = os.path.splitext(os.path.basename(a.data.rstrip("/")))[0]
    print(f"{name}: {len(ytr)} train / {len(yte)} test, {ncls} classes | Gabor maps {tuple(Mtr.shape[1:])} | device {dev} | seed {a.seed} ({time.time()-t0:.0f}s)", flush=True)
    rows = []
    def report(label, ptr, pte, note=""):
        t = time.time(); acc, d = ridge(ptr, ytr, pte, yte, ncls); rows.append(dict(variant=label, test_acc=acc, dims=d, note=note))
        print(f"  {label:46s} {acc:.4f}   dims {d:6d}  ({time.time()-t:.0f}s) {note}", flush=True)
    if a.suite == "streams": return streams_suite(a, ytr, yte, ncls, name, t0, Xtr, Xte)
    if a.suite == "mbsweep": return mbsweep_suite(a, Mtr, ytr, Mte, yte, ncls, name, t0)
    if a.suite == "mbfew": return mbfew_suite(a, Mtr, ytr, Mte, yte, ncls, name, t0)
    if a.suite == "scale": return scale_suite(a, Mtr, ytr, Mte, yte, ncls, name, t0)
    if a.suite == "push": return push_suite(a, Mtr, ytr, Mte, yte, ncls, name, t0)
    if a.suite == "artdecor": return artdecor_suite(a, Mtr, ytr, Mte, yte, ncls, name, t0)
    if a.suite == "decor": return decor_suite(a, Mtr, ytr, Mte, yte, ncls, name, t0)
    if a.suite == "learnctrl": return learnctrl_suite(a, Mtr, ytr, Mte, yte, ncls, name, t0)
    if a.suite == "efficient": return efficient_suite(a, Mtr, ytr, Mte, yte, ncls, name, t0)
    if a.suite == "relctrl": return relctrl_suite(a, Mtr, ytr, Mte, yte, ncls, name, t0)
    if a.suite == "compact": return compact_suite(a, Mtr, ytr, Mte, yte, ncls, name, t0)
    report("Gabor maps (base)", [Mtr], [Mte])
    Ltr, Lte = apply_item(LocalMB(C, n_kc=a.local_kc, seed=a.seed), Mtr, Mte)
    report("+ local mushroom body (fly-like)", [Mtr, Ltr], [Mte, Lte])
    Rtr, Rte = random_relu(Mtr, Mte, Ltr.size(1), a.seed); report("  control: + random ReLU (same size)", [Mtr, Rtr], [Mte, Rte])
    Ptr, Pte = apply_item(RelMem(C, seed=a.seed), Mtr, Mte)
    report("+ relational memory (parts + relations)", [Mtr, Ptr], [Mte, Pte])
    sp = 4 * 256
    report("+ parts only", [Mtr, Ptr[:, :sp]], [Mte, Pte[:, :sp]]); report("+ relations only", [Mtr, Ptr[:, sp:]], [Mte, Pte[:, sp:]])
    Rtr, Rte = random_relu(Mtr, Mte, Ptr.size(1), a.seed + 1); report("  control: + random ReLU (same size)", [Mtr, Rtr], [Mte, Rte])
    if not a.quick:
        Gtr, Gte = apply_item(GlobalMB(Mtr[0].numel(), seed=a.seed), Mtr, Mte, flat=True)
        report("+ global mushroom body (as in BioPlasticNet)", [Mtr, Gtr], [Mte, Gte])
        Rtr, Rte = random_relu(Mtr, Mte, Gtr.size(1), a.seed + 2); report("  control: + random ReLU (same size)", [Mtr, Rtr], [Mte, Rte])
        report("+ local MB + relational memory", [Mtr, Ltr, Ptr], [Mte, Lte, Pte])
        report("local mushroom body code alone", [Ltr], [Lte]); report("relational memory code alone", [Ptr], [Pte])
    out = f"gabor_items_{name}_seed{a.seed}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"wrote {out}  (total {time.time()-t0:.0f}s)")


def pca(Mtr, Mte, k):
    A = Mtr.reshape(len(Mtr), -1).to(dev); B_ = Mte.reshape(len(Mte), -1).to(dev); mu, sd = A.mean(0), A.std(0) + 1e-6
    A = (A - mu) / sd; B_ = (B_ - mu) / sd; ev, V = _eigh((A.t() @ A).double() / len(A)); V = V[:, -k:].float()
    return (A @ V).cpu(), (B_ @ V).cpu()


def compact_suite(a, Mtr, ytr, Mte, yte, ncls, name, t0):
    """equal-size comparisons: is the relational-memory code better than other codes with the same number of features?"""
    rows = []
    def report(label, ptr, pte):
        t = time.time(); acc, d = ridge(ptr, ytr, pte, yte, ncls); rows.append(dict(variant=label, test_acc=acc, dims=d))
        print(f"  {label:50s} {acc:.4f}   dims {d:6d}  ({time.time()-t:.0f}s)", flush=True); return d
    C = Mtr.size(1)
    Ptr, Pte = apply_item(RelMem(C, seed=a.seed), Mtr, Mte)
    keep = Ptr.std(0) > 1e-6; Ptr, Pte = Ptr[:, keep], Pte[:, keep]; k = int(keep.sum())   # drop unused memory slots
    report("Gabor maps (base)", [Mtr], [Mte])
    report("relational memory code alone", [Ptr], [Pte])
    R1tr, R1te = random_relu(Mtr, Mte, k, a.seed + 5); report("  control: random ReLU alone (same size)", [R1tr], [R1te])
    Qtr, Qte = pca(Mtr, Mte, k); report("  control: PCA of Gabor maps (same size)", [Qtr], [Qte])
    report("+ relational memory", [Mtr, Ptr], [Mte, Pte])
    report("  control: + random ReLU (same size)", [Mtr, R1tr], [Mte, R1te])
    Ltr, Lte = apply_item(LocalMB(C, n_kc=a.local_kc, seed=a.seed), Mtr, Mte)
    keep = Ltr.std(0) > 1e-6; Ltr, Lte = Ltr[:, keep], Lte[:, keep]
    report("+ local MB + relational memory", [Mtr, Ltr, Ptr], [Mte, Lte, Pte])
    R2tr, R2te = random_relu(Mtr, Mte, Ltr.size(1) + k, a.seed + 6); report("  control: + random ReLU (same size)", [Mtr, R2tr], [Mte, R2te])
    out = f"gabor_compact_{name}_seed{a.seed}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"wrote {out}  (total {time.time()-t0:.0f}s)")


def unlearned_memory(learned, Mtr, mode, seed):
    """same parts/relations structure and same number of used slots as a learned RelMem, but prototypes are NOT learned:
       mode 'gauss'   random unit directions
       mode 'samples' randomly picked training parts / neighbour pairs (stored once, never adapted)"""
    C = Mtr.size(1); m = RelMem(C, mp=len(learned.Wp), mr=len(learned.Wr), seed=seed); g = torch.Generator().manual_seed(seed + 123)
    m.mu, m.sd = learned.mu, learned.sd; m.n = list(learned.n)
    if mode == "gauss":
        m.Wp[:m.n[0]] = F.normalize(torch.randn(m.n[0], C, generator=g), dim=1).to(dev)
        m.Wr[:m.n[1]] = F.normalize(torch.randn(m.n[1], 2 * C, generator=g), dim=1).to(dev)
    else:
        idx = torch.randperm(len(Mtr), generator=g)[:2000]
        with torch.no_grad():
            T = m.tokens(Mtr[idx].to(dev)); P = m.pairs(T); T = T.reshape(-1, C); P = P.reshape(-1, 2 * C)
            m.Wp[:m.n[0]] = T[torch.randperm(len(T), generator=g)[:m.n[0]].to(dev)]
            m.Wr[:m.n[1]] = P[torch.randperm(len(P), generator=g)[:m.n[1]].to(dev)]
    return m


def relctrl_suite(a, Mtr, ytr, Mte, yte, ncls, name, t0):
    """does LEARNING the relations matter, or only the neighbour-pair structure? and does a bigger memory help?"""
    rows = []
    def report(label, ptr, pte):
        t = time.time(); acc, d = ridge(ptr, ytr, pte, yte, ncls); rows.append(dict(variant=label, test_acc=acc, dims=d))
        print(f"  {label:56s} {acc:.4f}   dims {d:6d}  ({time.time()-t:.0f}s)", flush=True)
    def code_of(item):
        with torch.no_grad():
            f = lambda M: torch.cat([item(M[s:s + 256].to(dev), False).cpu() for s in range(0, len(M), 256)])
            return f(Mtr), f(Mte)
    def nonconst(tr, te):
        keep = tr.std(0) > 1e-6; return tr[:, keep], te[:, keep]
    C = Mtr.size(1)
    report("Gabor maps (base)", [Mtr], [Mte])
    mem = RelMem(C, seed=a.seed); Ptr, Pte = nonconst(*apply_item(mem, Mtr, Mte)); k = Ptr.size(1)
    print(f"    learned memory uses {mem.n[0]} part and {mem.n[1]} relation slots", flush=True)
    report("+ relational memory (learned, ART)", [Mtr, Ptr], [Mte, Pte])
    Utr, Ute = nonconst(*code_of(unlearned_memory(mem, Mtr, "samples", a.seed)))
    report("  control: + same structure, random training samples", [Mtr, Utr], [Mte, Ute])
    Utr, Ute = nonconst(*code_of(unlearned_memory(mem, Mtr, "gauss", a.seed)))
    report("  control: + same structure, random directions", [Mtr, Utr], [Mte, Ute])
    Rtr, Rte = random_relu(Mtr, Mte, k, a.seed + 5); report("  control: + random ReLU (same size)", [Mtr, Rtr], [Mte, Rte])
    big = RelMem(C, mp=512, mr=1024, seed=a.seed); Btr, Bte = nonconst(*apply_item(big, Mtr, Mte))
    print(f"    big memory uses {big.n[0]} part and {big.n[1]} relation slots", flush=True)
    report("+ bigger relational memory (512 parts, 1024 relations)", [Mtr, Btr], [Mte, Bte])
    Utr, Ute = nonconst(*code_of(unlearned_memory(big, Mtr, "samples", a.seed)))
    report("  control: + same structure, random training samples", [Mtr, Utr], [Mte, Ute])
    Rtr, Rte = random_relu(Mtr, Mte, Btr.size(1), a.seed + 7); report("  control: + random ReLU (same size)", [Mtr, Rtr], [Mte, Rte])
    out = f"gabor_relctrl_{name}_seed{a.seed}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"wrote {out}  (total {time.time()-t0:.0f}s)")


def random_relational(Mtr, C, n_p, n_r, seed):
    """relational code with random-direction prototypes: no learning, one pass to compute"""
    m = RelMem(C, mp=n_p, mr=n_r, seed=seed); g = torch.Generator().manual_seed(seed + 321)
    m.tokens(Mtr[:2000].to(dev)); m.n = [n_p, n_r]                         # sets the channel statistics from training maps
    m.Wp[:] = F.normalize(torch.randn(n_p, C, generator=g), dim=1).to(dev)
    m.Wr[:] = F.normalize(torch.randn(n_r, 2 * C, generator=g), dim=1).to(dev)
    return m


def position_mix(Mtr, Mte, m, seed):
    """each Gabor channel is mixed across positions by m fixed random spatial maps, then ReLU (channel identity kept)"""
    G2 = Mtr.size(2) * Mtr.size(3); A = Mtr.reshape(len(Mtr), Mtr.size(1), G2)
    mu, sd = A.mean((0, 2)), A.std((0, 2)) + 1e-6
    R = (torch.randn(G2, m, generator=torch.Generator().manual_seed(seed + 77)) / G2 ** 0.5).to(dev)
    f = lambda M: torch.cat([torch.relu(((M[s:s + 1024].reshape(-1, M.size(1), G2) - mu[:, None]) / sd[:, None]).to(dev) @ R)
                             .reshape(min(1024, len(M) - s), -1).cpu() for s in range(0, len(M), 1024)])
    return f(Mtr), f(Mte)


def efficient_suite(a, Mtr, ytr, Mte, yte, ncls, name, t0):
    """cheap methods that worked: random-prototype relational code at 3 sizes, a grown learned memory, position mixing;
       every item next to random ReLU features of exactly the same size"""
    rows = []
    def report(label, ptr, pte):
        t = time.time(); acc, d = ridge(ptr, ytr, pte, yte, ncls); rows.append(dict(variant=label, test_acc=acc, dims=d))
        print(f"  {label:56s} {acc:.4f}   dims {d:6d}  ({time.time()-t:.0f}s)", flush=True); return d
    def code_of(item):
        with torch.no_grad():
            f = lambda M: torch.cat([item(M[s:s + 256].to(dev), False).cpu() for s in range(0, len(M), 256)])
            return f(Mtr), f(Mte)
    def nonconst(tr, te):
        keep = tr.std(0) > 1e-6; return tr[:, keep], te[:, keep]
    def with_control(label, Itr, Ite, cseed):
        report(label, [Mtr, Itr], [Mte, Ite])
        Rtr, Rte = random_relu(Mtr, Mte, Itr.size(1), cseed); report("  control: + random ReLU (same size)", [Mtr, Rtr], [Mte, Rte])
    C = Mtr.size(1)
    report("Gabor maps (base)", [Mtr], [Mte])
    best = None
    for i, (n_p, n_r) in enumerate([(150, 300), (300, 600), (600, 1200)]):
        t = time.time(); Rtr, Rte = nonconst(*code_of(random_relational(Mtr, C, n_p, n_r, a.seed))); ct = time.time() - t
        with_control(f"+ relational code, random prototypes {n_p}+{n_r} ({ct:.0f}s)", Rtr, Rte, a.seed + 10 + i)
        best = (Rtr, Rte)
    t = time.time(); mem = RelMem(C, mp=600, mr=1200, rho=0.4, recruit=0.5, seed=a.seed); Ltr, Lte = nonconst(*apply_item(mem, Mtr, Mte)); ct = time.time() - t
    print(f"    grown learned memory uses {mem.n[0]} part and {mem.n[1]} relation slots", flush=True)
    with_control(f"+ relational memory, learned (ART rho 0.4, {ct:.0f}s)", Ltr, Lte, a.seed + 20)
    Utr, Ute = nonconst(*code_of(random_relational(Mtr, C, mem.n[0], mem.n[1], a.seed + 1)))
    report(f"  control: + random prototypes, same {mem.n[0]}+{mem.n[1]}", [Mtr, Utr], [Mte, Ute])
    del Ltr, Lte, Utr, Ute, mem; import gc; gc.collect()
    t = time.time(); Ptr, Pte = position_mix(Mtr, Mte, 32, a.seed); ct = time.time() - t
    with_control(f"+ position mixing, 32 fixed random maps ({ct:.0f}s)", Ptr, Pte, a.seed + 30)
    Ctr, Cte = torch.cat([best[0], Ptr], 1), torch.cat([best[1], Pte], 1)
    with_control("+ relational code (600+1200) + position mixing", Ctr, Cte, a.seed + 40)
    out = f"gabor_efficient_{name}_seed{a.seed}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"wrote {out}  (total {time.time()-t0:.0f}s)")


def token_stats(Mtr, whiten, n_img=4000, seed=0, power=1.0, eps=0.01):
    """channel mean/sd from training maps and, optionally, a regularised ZCA whitening matrix (no labels)"""
    idx = torch.randperm(len(Mtr), generator=torch.Generator().manual_seed(seed + 5))[:n_img]
    T = Mtr[idx].to(dev).permute(0, 2, 3, 1).reshape(-1, Mtr.size(1)); mu, sd = T.mean(0), T.std(0) + 1e-6
    W = None
    if whiten:
        Z = (T - mu) / sd; ev, V = _eigh((Z.t() @ Z / len(Z)).double()); ev, V = ev.float().clamp_min(0), V.float()
        W = V @ torch.diag((ev + eps * ev.mean()) ** (-power / 2)) @ V.t()   # power 1: full ZCA, power 0.5: half way
    return mu, sd, W


def new_mem(C, stats, n_p, n_r, seed, **kw):
    m = RelMem(C, mp=n_p, mr=n_r, seed=seed, **kw); m.mu, m.sd, m.white = stats; return m


def sample_vectors(m, Mtr, seed, n_img=2000, n_max=200000):
    g = torch.Generator().manual_seed(seed + 9); idx = torch.randperm(len(Mtr), generator=g)[:n_img]
    with torch.no_grad():
        T = m.tokens(Mtr[idx].to(dev)); P = m.pairs(T)
        T = T.reshape(-1, T.size(-1)); P = P.reshape(-1, P.size(-1))
        P = P[torch.randperm(len(P), generator=g)[:n_max].to(dev)]
    return T, P


def spherical_kmeans(V, k, seed, iters=20, decor=0.0, dsteps=3):
    """decor > 0: after every update, push prototypes apart (step on ||W W^T - I||^2, scaled by decor / k; above ~4 it overshoots)"""
    g = torch.Generator().manual_seed(seed + 11); W = V[torch.randperm(len(V), generator=g)[:k].to(dev)].clone()
    for _ in range(iters):
        a = torch.cat([(V[s:s + 50000] @ W.t()).argmax(1) for s in range(0, len(V), 50000)])
        S = torch.zeros_like(W).index_add_(0, a, V); cnt = torch.bincount(a, minlength=k)
        empty = cnt == 0
        if empty.any(): S[empty] = V[torch.randint(len(V), (int(empty.sum()),), generator=g).to(dev)]
        W = F.normalize(S, dim=1)
        for _i in range(dsteps if decor > 0 else 0):             # decorrelation push after every centroid update;
            Gm = W @ W.t() - torch.eye(k, device=W.device)       # same total push for any dsteps, smaller steps are more stable
            W = F.normalize(W - (decor * 3 / dsteps / k) * (Gm @ W), dim=1)
    return W


def proto_diag(W, V):
    """how the prototypes cover the data: share of wins taken by the top 10 % of prototypes, mean |cos| between prototypes"""
    a = torch.cat([(V[s:s + 50000] @ W.t()).argmax(1) for s in range(0, len(V), 50000)])
    c = torch.bincount(a, minlength=len(W)).float().sort(descending=True).values
    top = float(c[:max(1, len(W) // 10)].sum() / c.sum()); dead = float((c == 0).float().mean())
    G = (W @ W.t()).abs(); off = float((G.sum() - G.diagonal().sum()) / (len(W) * (len(W) - 1)))
    return top, dead, off


def learnctrl_suite(a, Mtr, ytr, Mte, yte, ncls, name, t0):
    """why does learning not beat random prototypes?  same relational code (300 parts + 600 relations), prototypes from:
       random directions | random samples | spherical k-means | ART (lr 0.05) | ART (lr 1e-7: recruitment only, no movement),
       each with raw and with ZCA-whitened tokens; plus coverage diagnostics"""
    rows = []
    def report(label, ptr, pte, extra=None):
        t = time.time(); acc, d = ridge(ptr, ytr, pte, yte, ncls); r = dict(variant=label, test_acc=acc, dims=d); r.update(extra or {}); rows.append(r)
        ex = "" if not extra else f"  top10%-wins {extra['top10_share']:.2f}  unused {extra['unused']:.2f}  mean|cos| {extra['mean_cos']:.3f}"
        print(f"  {label:44s} {acc:.4f}   dims {d:6d}  ({time.time()-t:.0f}s){ex}", flush=True)
    def code_of(item):
        with torch.no_grad():
            f = lambda M: torch.cat([item(M[s:s + 256].to(dev), False).cpu() for s in range(0, len(M), 256)])
            return f(Mtr), f(Mte)
    C = Mtr.size(1); n_p, n_r = 300, 600; g = torch.Generator().manual_seed(a.seed + 3)
    report("Gabor maps (base)", [Mtr], [Mte])
    for whiten in (False, True):
        tag = "whitened" if whiten else "raw"; stats = token_stats(Mtr, whiten, seed=a.seed)
        probe = new_mem(C, stats, n_p, n_r, a.seed); Ts, Ps = sample_vectors(probe, Mtr, a.seed)
        for kind in ["random directions", "random samples", "k-means", "ART lr 0.05", "ART lr 1e-7"]:
            t = time.time(); m = new_mem(C, stats, n_p, n_r, a.seed, rho=0.4, recruit=0.5, lr=(1e-7 if kind == "ART lr 1e-7" else 0.05))
            if kind == "random directions":
                m.Wp[:] = F.normalize(torch.randn(n_p, C, generator=g), dim=1).to(dev); m.Wr[:] = F.normalize(torch.randn(n_r, 2 * C, generator=g), dim=1).to(dev); m.n = [n_p, n_r]
            elif kind == "random samples":
                m.Wp[:] = Ts[torch.randperm(len(Ts), generator=g)[:n_p].to(dev)]; m.Wr[:] = Ps[torch.randperm(len(Ps), generator=g)[:n_r].to(dev)]; m.n = [n_p, n_r]
            elif kind == "k-means":
                m.Wp[:] = spherical_kmeans(Ts, n_p, a.seed); m.Wr[:] = spherical_kmeans(Ps, n_r, a.seed + 1); m.n = [n_p, n_r]
            if kind.startswith("ART"):
                Ktr, Kte = apply_item(m, Mtr, Mte)
            else:
                Ktr, Kte = code_of(m)
            top, dead, off = proto_diag(m.Wr[:m.n[1]], Ps)
            report(f"+ {kind} ({tag}, {m.n[0]}+{m.n[1]}, {time.time()-t:.0f}s)", [Mtr, Ktr], [Mte, Kte],
                   dict(top10_share=top, unused=dead, mean_cos=off, whiten=whiten, kind=kind))
            del Ktr, Kte, m
        del Ts, Ps, probe
    Rtr, Rte = random_relu(Mtr, Mte, rows[1]["dims"] - Mtr[0].numel(), a.seed + 50)
    report("  control: + random ReLU (same size)", [Mtr, Rtr], [Mte, Rte])
    out = f"gabor_learnctrl_{name}_seed{a.seed}.csv"
    keys = sorted({k for r in rows for k in r}, key=lambda k: ["variant", "test_acc", "dims"].index(k) if k in ["variant", "test_acc", "dims"] else 9)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(f"wrote {out}  (total {time.time()-t0:.0f}s)")


def decor_suite(a, Mtr, ytr, Mte, yte, ncls, name, t0):
    """can learned prototypes beat random directions if redundancy is removed without full whitening?
       (a) k-means on raw tokens with a decorrelation push, (b) partial whitening, random vs k-means"""
    rows = []
    def report(label, ptr, pte, extra=None):
        t = time.time(); acc, d = ridge(ptr, ytr, pte, yte, ncls); r = dict(variant=label, test_acc=acc, dims=d); r.update(extra or {}); rows.append(r)
        ex = "" if not extra else f"  top10%-wins {extra['top10_share']:.2f}  mean|cos| {extra['mean_cos']:.3f}"
        print(f"  {label:52s} {acc:.4f}   dims {d:6d}  ({time.time()-t:.0f}s){ex}", flush=True)
    def code_of(item):
        with torch.no_grad():
            f = lambda M: torch.cat([item(M[s:s + 256].to(dev), False).cpu() for s in range(0, len(M), 256)])
            return f(Mtr), f(Mte)
    C = Mtr.size(1); n_p, n_r = 300, 600; g = torch.Generator().manual_seed(a.seed + 3)
    report("Gabor maps (base)", [Mtr], [Mte])
    settings = [("raw", dict(whiten=False)), ("half-whitened (power 0.5)", dict(whiten=True, power=0.5)),
                ("soft-whitened (eps 1)", dict(whiten=True, eps=1.0))]
    for tag, kw in settings:
        stats = token_stats(Mtr, seed=a.seed, **kw); probe = new_mem(C, stats, n_p, n_r, a.seed); Ts, Ps = sample_vectors(probe, Mtr, a.seed)
        kinds = [("random directions", 0.0), ("k-means", 0.0)] + ([("k-means + decorrelation 1", 1.0), ("k-means + decorrelation 2", 2.0), ("k-means + decorrelation 4", 4.0)] if tag == "raw" else [])
        for kind, dc in kinds:
            m = new_mem(C, stats, n_p, n_r, a.seed); m.n = [n_p, n_r]
            if kind == "random directions":
                m.Wp[:] = F.normalize(torch.randn(n_p, C, generator=g), dim=1).to(dev); m.Wr[:] = F.normalize(torch.randn(n_r, 2 * C, generator=g), dim=1).to(dev)
            else:
                m.Wp[:] = spherical_kmeans(Ts, n_p, a.seed, decor=dc); m.Wr[:] = spherical_kmeans(Ps, n_r, a.seed + 1, decor=dc)
            Ktr, Kte = code_of(m); top, dead, off = proto_diag(m.Wr, Ps)
            report(f"+ {kind} ({tag})", [Mtr, Ktr], [Mte, Kte], dict(top10_share=top, mean_cos=off))
            del Ktr, Kte, m
        del Ts, Ps, probe
    Rtr, Rte = random_relu(Mtr, Mte, rows[1]["dims"] - Mtr[0].numel(), a.seed + 50)
    report("  control: + random ReLU (same size)", [Mtr, Rtr], [Mte, Rte])
    out = f"gabor_decor_{name}_seed{a.seed}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["variant", "test_acc", "dims", "top10_share", "mean_cos"]); w.writeheader(); w.writerows(rows)
    print(f"wrote {out}  (total {time.time()-t0:.0f}s)")


def artdecor_suite(a, Mtr, ytr, Mte, yte, ncls, name, t0):
    """ART (local, online, competitive Hebbian-like) with anti-Hebbian decorrelation vs k-means + decorrelation.
       Per-batch strength is scaled so that the total push over one pass equals that of k-means at the same nominal strength
       (k-means: 20 updates x 3 steps)."""
    rows = []
    def report(label, ptr, pte, extra=None):
        t = time.time(); acc, d = ridge(ptr, ytr, pte, yte, ncls); r = dict(variant=label, test_acc=acc, dims=d); r.update(extra or {}); rows.append(r)
        ex = "" if not extra else f"  top10%-wins {extra['top10_share']:.2f}  mean|cos| {extra['mean_cos']:.3f}"
        print(f"  {label:46s} {acc:.4f}   dims {d:6d}  ({time.time()-t:.0f}s){ex}", flush=True)
    def code_of(item):
        with torch.no_grad():
            f = lambda M: torch.cat([item(M[s:s + 256].to(dev), False).cpu() for s in range(0, len(M), 256)])
            return f(Mtr), f(Mte)
    C = Mtr.size(1); n_p, n_r = 300, 600; g = torch.Generator().manual_seed(a.seed + 3)
    n_batches = math.ceil(len(Mtr) / 64)
    report("Gabor maps (base)", [Mtr], [Mte])
    stats = token_stats(Mtr, False, seed=a.seed); probe = new_mem(C, stats, n_p, n_r, a.seed); Ts, Ps = sample_vectors(probe, Mtr, a.seed)
    m = new_mem(C, stats, n_p, n_r, a.seed); m.n = [n_p, n_r]
    m.Wp[:] = F.normalize(torch.randn(n_p, C, generator=g), dim=1).to(dev); m.Wr[:] = F.normalize(torch.randn(n_r, 2 * C, generator=g), dim=1).to(dev)
    Ktr, Kte = code_of(m); top, _, off = proto_diag(m.Wr, Ps); report("+ random directions", [Mtr, Ktr], [Mte, Kte], dict(top10_share=top, mean_cos=off))
    m = new_mem(C, stats, n_p, n_r, a.seed); m.n = [n_p, n_r]
    m.Wp[:] = spherical_kmeans(Ts, n_p, a.seed, decor=4.0); m.Wr[:] = spherical_kmeans(Ps, n_r, a.seed + 1, decor=4.0)
    Ktr, Kte = code_of(m); top, _, off = proto_diag(m.Wr, Ps); report("+ k-means + decorrelation 4", [Mtr, Ktr], [Mte, Kte], dict(top10_share=top, mean_cos=off))
    for dc in [float(x) for x in a.art_decors.split(',')]:
        t = time.time(); m = new_mem(C, stats, n_p, n_r, a.seed, rho=0.4, recruit=0.5, decor=dc * 60 / n_batches)
        Ktr, Kte = apply_item(m, Mtr, Mte); top, _, off = proto_diag(m.Wr[:m.n[1]], Ps)
        report(f"+ ART" + (f" + decorrelation {dc:g}" if dc else "") + f" ({m.n[0]}+{m.n[1]})", [Mtr, Ktr], [Mte, Kte], dict(top10_share=top, mean_cos=off))
        del Ktr, Kte, m
    Rtr, Rte = random_relu(Mtr, Mte, rows[1]["dims"] - Mtr[0].numel(), a.seed + 50)
    report("  control: + random ReLU (same size)", [Mtr, Rtr], [Mte, Rte])
    out = f"gabor_artdecor{a.tag}_{name}_seed{a.seed}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["variant", "test_acc", "dims", "top10_share", "mean_cos"]); w.writeheader(); w.writerows(rows)
    print(f"wrote {out}  (total {time.time()-t0:.0f}s)")


def push_suite(a, Mtr, ytr, Mte, yte, ncls, name, t0):
    """(1) stronger, stable decorrelation (12 small steps per k-means update), raw and soft-whitened tokens, at 300+600;
       (2) scale-up to 600+1200: random directions vs k-means + decorrelation, with a same-size random ReLU control"""
    rows = []
    def report(label, ptr, pte, extra=None):
        t = time.time(); acc, d = ridge(ptr, ytr, pte, yte, ncls); r = dict(variant=label, test_acc=acc, dims=d); r.update(extra or {}); rows.append(r)
        ex = "" if not extra else f"  mean|cos| {extra['mean_cos']:.3f}"
        print(f"  {label:58s} {acc:.4f}   dims {d:6d}  ({time.time()-t:.0f}s){ex}", flush=True)
    def code_of(item):
        with torch.no_grad():
            f = lambda M: torch.cat([item(M[s:s + 256].to(dev), False).cpu() for s in range(0, len(M), 256)])
            return f(Mtr), f(Mte)
    C = Mtr.size(1); g = torch.Generator().manual_seed(a.seed + 3)
    def run(label, stats, Ts, Ps, n_p, n_r, kind, decor=0.0, dsteps=3):
        m = new_mem(C, stats, n_p, n_r, a.seed); m.n = [n_p, n_r]
        if kind == "random":
            m.Wp[:] = F.normalize(torch.randn(n_p, C, generator=g), dim=1).to(dev); m.Wr[:] = F.normalize(torch.randn(n_r, 2 * C, generator=g), dim=1).to(dev)
        else:
            m.Wp[:] = spherical_kmeans(Ts, n_p, a.seed, decor=decor, dsteps=dsteps); m.Wr[:] = spherical_kmeans(Ps, n_r, a.seed + 1, decor=decor, dsteps=dsteps)
        Ktr, Kte = code_of(m); _, _, off = proto_diag(m.Wr, Ps); report(label, [Mtr, Ktr], [Mte, Kte], dict(mean_cos=off)); return Ktr.size(1)
    report("Gabor maps (base)", [Mtr], [Mte])
    raw = token_stats(Mtr, False, seed=a.seed); soft = token_stats(Mtr, True, seed=a.seed, eps=1.0)
    for tag, stats in [("raw", raw), ("soft-whitened", soft)]:
        Ts, Ps = sample_vectors(new_mem(C, stats, 300, 600, a.seed), Mtr, a.seed)
        run(f"300+600 k-means + decorrelation 4 ({tag})", stats, Ts, Ps, 300, 600, "kmeans", 4.0, 3)
        run(f"300+600 k-means + stable decorrelation 8 ({tag})", stats, Ts, Ps, 300, 600, "kmeans", 8.0, 12)
        if tag == "raw": run(f"300+600 k-means + stable decorrelation 16 ({tag})", stats, Ts, Ps, 300, 600, "kmeans", 16.0, 12)
        del Ts, Ps
    Ts, Ps = sample_vectors(new_mem(C, raw, 600, 1200, a.seed), Mtr, a.seed)
    k = run("600+1200 random directions (raw)", raw, Ts, Ps, 600, 1200, "random")
    run("600+1200 k-means + decorrelation 4 (raw)", raw, Ts, Ps, 600, 1200, "kmeans", 4.0, 3)
    run("600+1200 k-means + stable decorrelation 8 (raw)", raw, Ts, Ps, 600, 1200, "kmeans", 8.0, 12)
    Rtr, Rte = random_relu(Mtr, Mte, k, a.seed + 60); report("  600+1200 control: + random ReLU (same size)", [Mtr, Rtr], [Mte, Rte])
    out = f"gabor_push_{name}_seed{a.seed}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["variant", "test_acc", "dims", "mean_cos"]); w.writeheader(); w.writerows(rows)
    print(f"wrote {out}  (total {time.time()-t0:.0f}s)")


def scale_suite(a, Mtr, ytr, Mte, yte, ncls, name, t0):
    """600+1200 prototypes: local ART + anti-Hebbian decorrelation (0.25, 0.5) vs k-means + decorrelation 4,
       random directions and a same-size random ReLU control"""
    rows = []
    def report(label, ptr, pte, extra=None):
        t = time.time(); acc, d = ridge(ptr, ytr, pte, yte, ncls); r = dict(variant=label, test_acc=acc, dims=d); r.update(extra or {}); rows.append(r)
        ex = "" if not extra else f"  mean|cos| {extra['mean_cos']:.3f}"
        print(f"  {label:46s} {acc:.4f}   dims {d:6d}  ({time.time()-t:.0f}s){ex}", flush=True)
    def code_of(item):
        with torch.no_grad():
            f = lambda M: torch.cat([item(M[s:s + 256].to(dev), False).cpu() for s in range(0, len(M), 256)])
            return f(Mtr), f(Mte)
    C = Mtr.size(1); n_p, n_r = 600, 1200; g = torch.Generator().manual_seed(a.seed + 3); n_batches = math.ceil(len(Mtr) / 64)
    report("Gabor maps (base)", [Mtr], [Mte])
    stats = token_stats(Mtr, False, seed=a.seed); Ts, Ps = sample_vectors(new_mem(C, stats, n_p, n_r, a.seed), Mtr, a.seed)
    m = new_mem(C, stats, n_p, n_r, a.seed); m.n = [n_p, n_r]
    m.Wp[:] = F.normalize(torch.randn(n_p, C, generator=g), dim=1).to(dev); m.Wr[:] = F.normalize(torch.randn(n_r, 2 * C, generator=g), dim=1).to(dev)
    Ktr, Kte = code_of(m); k = Ktr.size(1); _, _, off = proto_diag(m.Wr, Ps); report("+ random directions", [Mtr, Ktr], [Mte, Kte], dict(mean_cos=off)); del Ktr, Kte
    m = new_mem(C, stats, n_p, n_r, a.seed); m.n = [n_p, n_r]
    m.Wp[:] = spherical_kmeans(Ts, n_p, a.seed, decor=4.0); m.Wr[:] = spherical_kmeans(Ps, n_r, a.seed + 1, decor=4.0)
    Ktr, Kte = code_of(m); _, _, off = proto_diag(m.Wr, Ps); report("+ k-means + decorrelation 4", [Mtr, Ktr], [Mte, Kte], dict(mean_cos=off)); del Ktr, Kte
    for dc in [0.25, 0.5]:
        m = new_mem(C, stats, n_p, n_r, a.seed, rho=0.4, recruit=0.5, decor=dc * 60 / n_batches)
        Ktr, Kte = apply_item(m, Mtr, Mte); _, _, off = proto_diag(m.Wr[:m.n[1]], Ps)
        report(f"+ ART + decorrelation {dc:g} ({m.n[0]}+{m.n[1]})", [Mtr, Ktr], [Mte, Kte], dict(mean_cos=off)); del Ktr, Kte, m
    Rtr, Rte = random_relu(Mtr, Mte, k, a.seed + 60); report("  control: + random ReLU (same size)", [Mtr, Rtr], [Mte, Rte])
    out = f"gabor_scale_{name}_seed{a.seed}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["variant", "test_acc", "dims", "mean_cos"]); w.writeheader(); w.writerows(rows)
    print(f"wrote {out}  (total {time.time()-t0:.0f}s)")


def mbfew_suite(a, Mtr, ytr, Mte, yte, ncls, name, t0):
    """few-shot test of the mushroom body: random vs learned (Hebbian + anti-Hebbian decorrelation) Kenyon-cell weights,
       alone and with the relational memory (ART + decorrelation 0.5, 600+1200), against same-size random ReLU features.
       All items learn on the 50000 unlabelled training images; labels only for 10 or 100 images per class (5 random draws)."""
    g = np.random.default_rng(a.seed + 100); shots = [10, 100]; draws = 5
    episodes = {(k, e): np.concatenate([g.choice(np.where(ytr == c)[0], k, replace=False) for c in range(ncls)]) for k in shots for e in range(draws)}
    pool = np.unique(np.concatenate(list(episodes.values()))); pos = {int(i): j for j, i in enumerate(pool)}
    Mp = Mtr[torch.as_tensor(pool)]; Mu = Mtr[torch.randperm(len(Mtr), generator=torch.Generator().manual_seed(a.seed))[:5000]]
    C = Mtr.size(1); n_batches = math.ceil(len(Mtr) / 64); feats = {}
    def add(label, item):
        t = time.time(); P, T, U = train_then_code(item, Mtr, [Mp, Mte, Mu]); feats[label] = (P, T, U)
        print(f"  learned {label} ({time.time()-t:.0f}s, {P.size(1)} dims)", flush=True)
    stats = token_stats(Mtr, False, seed=a.seed)
    add("relational memory", new_mem(C, stats, 600, 1200, a.seed, rho=0.4, recruit=0.5, decor=0.5 * 60 / n_batches))
    add("MB random weights", LocalMB(C, n_kc=1024, seed=a.seed))
    add("MB learned + decorrelation", LearnedLocalMB(C, n_kc=1024, seed=a.seed, decor=0.5 * 60 / n_batches))
    flat = lambda M: M.reshape(len(M), -1)
    G = (flat(Mp), flat(Mte), flat(Mu))
    def relu_like(k, cs):
        A = torch.cat([G[0], G[1], G[2]]); P, _ = random_relu(A, A[:1], k, cs); return P[:len(G[0])], P[len(G[0]):len(G[0]) + len(G[1])], P[len(G[0]) + len(G[1]):]
    def cat(*xs): return tuple(torch.cat([x[i] for x in xs], 1) for i in range(3))
    R, MBr, MBl = feats["relational memory"], feats["MB random weights"], feats["MB learned + decorrelation"]
    variants = [("Gabor maps (base)", G),
                ("+ MB random weights", cat(G, MBr)), ("+ MB learned + decorrelation", cat(G, MBl)),
                ("  control: + random ReLU (MB size)", cat(G, relu_like(MBr[0].size(1), a.seed + 70))),
                ("+ relational memory", cat(G, R)),
                ("+ relational memory + MB learned", cat(G, R, MBl)),
                ("  control: + random ReLU (memory + MB size)", cat(G, relu_like(R[0].size(1) + MBl[0].size(1), a.seed + 71))),
                ("MB learned + decorrelation alone", MBl), ("MB random weights alone", MBr)]
    rows = []
    for label, (P, T, U) in variants:
        keep = U.std(0) > 1e-6; P, T, U = P[:, keep], T[:, keep], U[:, keep]; mu, sd = U.mean(0), U.std(0)   # unlabelled statistics only
        for k in shots:
            r = [few_shot_eval(P[[pos[int(i)] for i in episodes[(k, e)]]], ytr[episodes[(k, e)]], T, yte, ncls, mu, sd) for e in range(draws)]
            ncm, rid = np.mean([x[0] for x in r]), np.mean([x[1] for x in r])
            rows.append(dict(variant=label, shots=k, ncm=ncm, ridge=rid, dims=int(keep.sum())))
            print(f"  {label:46s} {k:3d}-shot  nearest-mean {ncm:.4f}  ridge {rid:.4f}  dims {int(keep.sum())}", flush=True)
    out = f"gabor_mbfew_{name}_seed{a.seed}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"wrote {out}  (total {time.time()-t0:.0f}s)")


def mbsweep_suite(a, Mtr, ytr, Mte, yte, ncls, name, t0):
    """is sparsity what makes the mushroom body lose? local MB at 5/10/20/50 % active, with and without L2 normalisation after the
       ReLU, all labels, each next to a same-size random ReLU control (with the same normalisation option)"""
    rows = []
    def report(label, ptr, pte, extra=None):
        t = time.time(); acc, d = ridge(ptr, ytr, pte, yte, ncls); r = dict(variant=label, test_acc=acc, dims=d); r.update(extra or {}); rows.append(r)
        ex = "" if not extra else f"  active {extra['active']:.3f}  max/mean {extra['max_over_mean']:.1f}"
        print(f"  {label:46s} {acc:.4f}   dims {d:6d}  ({time.time()-t:.0f}s){ex}", flush=True)
    C = Mtr.size(1)
    report("Gabor maps (base)", [Mtr], [Mte])
    for l2 in (False, True):
        tag = "L2" if l2 else "no norm"
        for sp in (0.05, 0.10, 0.20, 0.50):
            mb = LocalMB(C, n_kc=1024, sparsity=sp, seed=a.seed, l2=l2); Ltr, Lte = apply_item(mb, Mtr, Mte)
            st = dict(active=mb.stat[0] / mb.stat[3], max_over_mean=mb.stat[1] / mb.stat[3], sparsity=sp, l2=l2)
            report(f"+ local MB {int(sp*100)}% active, {tag}", [Mtr, Ltr], [Mte, Lte], st); k = Ltr.size(1); del Ltr, Lte
        Rtr, Rte = random_relu(Mtr, Mte, k, a.seed + 80)
        if l2: Rtr, Rte = F.normalize(Rtr, dim=1), F.normalize(Rte, dim=1)
        report(f"  control: + random ReLU (same size), {tag}", [Mtr, Rtr], [Mte, Rte]); del Rtr, Rte
    out = f"gabor_mbsweep_{name}_seed{a.seed}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["variant", "test_acc", "dims", "active", "max_over_mean", "sparsity", "l2"]); w.writeheader(); w.writerows(rows)
    print(f"wrote {out}  (total {time.time()-t0:.0f}s)")


def streams_suite(a, ytr, yte, ncls, name, t0, Xtr, Xte):
    """does a separate relational memory per Gabor frequency (stream) help, and do more frequencies help?
       3 frequencies (0.06-0.40) vs 6 (0.04-0.45); one shared memory vs one memory per frequency; same total prototype budget
       (300 parts + 600 relations); all ART + maturation + anti-Hebbian decorrelation 0.5; same-size random ReLU controls"""
    rows = []
    def report(label, ptr, pte):
        t = time.time(); acc, d = ridge(ptr, ytr, pte, yte, ncls); rows.append(dict(variant=label, test_acc=acc, dims=d))
        print(f"  {label:52s} {acc:.4f}   dims {d:6d}  ({time.time()-t:.0f}s)", flush=True)
        with open(f"gabor_streams_{name}_seed{a.seed}.partial.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    n_batches = math.ceil(len(Xtr) / 64)
    def memory(Mtr_, Mte_, n_p, n_r, seed):
        C = Mtr_.size(1); stats = token_stats(Mtr_, False, seed=seed)
        m = new_mem(C, stats, n_p, n_r, seed, rho=0.4, recruit=0.5, decor=0.5 * 60 / n_batches); return apply_item(m, Mtr_, Mte_)
    for nf, fmin, fmax in [(3, 0.06, 0.40), (6, 0.04, 0.45)]:
        t = time.time(); Mtr, Mte = gabor_maps(Xtr, a.grid, n_freqs=nf, fmin=fmin, fmax=fmax), gabor_maps(Xte, a.grid, n_freqs=nf, fmin=fmin, fmax=fmax)
        print(f"  -- {nf} frequencies: Gabor maps {tuple(Mtr.shape[1:])} ({time.time()-t:.0f}s)", flush=True)
        report(f"{nf} freq: Gabor maps", [Mtr], [Mte])
        Str, Ste = memory(Mtr, Mte, 300, 600, a.seed)
        report(f"{nf} freq: + one shared memory (300+600)", [Mtr, Str], [Mte, Ste]); k = Str.size(1); del Str, Ste
        ptr, pte = [], []
        for f in range(nf):                                       # channel order: colour channel x frequency x orientation
            idx = torch.tensor([c * nf * 8 + f * 8 + o for c in range(3) for o in range(8)])
            Ftr, Fte = memory(Mtr[:, idx], Mte[:, idx], 300 // nf, 600 // nf, a.seed + 100 * (f + 1)); ptr.append(Ftr); pte.append(Fte)
        report(f"{nf} freq: + one memory per frequency ({nf} x {300//nf}+{600//nf})", [Mtr] + ptr, [Mte] + pte); del ptr, pte
        Rtr, Rte = random_relu(Mtr, Mte, k, a.seed + 40 + nf); report(f"{nf} freq:   control: + random ReLU (same size)", [Mtr, Rtr], [Mte, Rte])
        del Mtr, Mte, Rtr, Rte; gc.collect()
    out = f"gabor_streams_{name}_seed{a.seed}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    os.remove(f"gabor_streams_{name}_seed{a.seed}.partial.csv"); print(f"wrote {out}  (total {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()

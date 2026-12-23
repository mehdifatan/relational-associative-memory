"""MiniVisNet: a small, fast test bed for the VisNet / BioPlasticNet front end (GPU or CPU).

Same front end idea as VisNet_DoG_RGB_WTA_Cifar10.py (DoG opponent colour -> Gabor energy), but fast:
  1. opponent colour: luminance, R-G, B-(R+G)/2, each DoG-filtered (as in VisNet)
  2. Gabor energy bank: n_freqs log-spaced frequencies (cycles/pixel) x n_oris orientations uniform over 180 deg,
     quadrature pair -> phase-invariant magnitude. Kernel size grows with wavelength.
  3. optional Hebbian competitive layer: K neurons per location, winner-take-all with the instar rule
     dw_winner = lr * (x - w_winner)  (= online spherical k-means; no labels), weights shared over positions,
     triangle activation max(0, mean_dist - dist_k)
  4. spatial average pooling (q x q regions) -> ridge read-out. Labels are used ONLY in the read-out.

usage:
  python minivisnet.py sweep  N_TRAIN N_TEST            # compare Gabor banks (3x4 legacy, 3x8, 6x8, 15x8), with and without the Hebbian layer
  python minivisnet.py layer2 N_TRAIN N_TEST [NF NO K1 K2]   # second competitive Hebbian layer on 3x3 neighbourhoods vs a random control
  python minivisnet.py layer2b N_TRAIN N_TEST [NF NO K1 K2]  # controls: L1 random, L2 whitened, L2 whitened + ART vigilance
  python minivisnet.py tokens N_TRAIN N_TEST NF NO K    # save 8x8 token maps of one configuration for relational_attention_lab.py (maps mode)
"""
import os, sys, time, math
import numpy as np, torch, torch.nn.functional as F

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NORM_W = os.environ.get("NORM_W", "0") == "1"   # weight normalisation after Hebbian updates: OFF by default (the instar form w += lr*(x - w) keeps weights bounded)


def _solve(A, B):                                       # torch.linalg.solve exists only from torch 1.8
    if hasattr(torch, "linalg") and hasattr(torch.linalg, "solve"): return torch.linalg.solve(A, B)
    return torch.solve(B, A)[0]


def load_cifar10(data_dir="./cifar_np"):
    """Finds CIFAR-10 (python version): ./cifar_np, Google Drive, any Kaggle input dataset; downloads only if none is found."""
    import pickle, tarfile, urllib.request, glob, shutil
    d = os.path.join(data_dir, "cifar-10-batches-py")
    if not os.path.isdir(d):
        found = [p for p in glob.glob("/kaggle/input/**/cifar-10-batches-py", recursive=True) + glob.glob("/content/drive/MyDrive/**/cifar-10-batches-py", recursive=True) if os.path.isfile(os.path.join(p, "data_batch_1"))]
        tars = glob.glob("/kaggle/input/**/cifar-10-python.tar.gz", recursive=True) + glob.glob("/content/drive/MyDrive/cifar_np/c10.tar.gz")
        os.makedirs(data_dir, exist_ok=True)
        if found: print("CIFAR found at", found[0], flush=True); d = found[0]
        elif tars: print("CIFAR archive found at", tars[0], "- extracting", flush=True); tarfile.open(tars[0]).extractall(data_dir)
        else:
            print("CIFAR not found locally -> downloading 163 MB from cs.toronto.edu (can take 2-18 min; on Kaggle turn Internet ON)", flush=True)
            f = os.path.join(data_dir, "c10.tar.gz"); t = time.time(); last = [0]
            def hook(b, bs, tot):
                mb = b * bs / 1e6
                if mb - last[0] > 10: last[0] = mb; print(f"  {mb:.0f}/{tot/1e6:.0f} MB  {time.time()-t:.0f}s", flush=True)
            urllib.request.urlretrieve("https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz", f, hook); tarfile.open(f).extractall(data_dir)
    def rd(name):
        with open(os.path.join(d, name), "rb") as fh: b = pickle.load(fh, encoding="latin1")
        return b["data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0, np.array(b["labels"])
    parts = [rd(f"data_batch_{i}") for i in range(1, 6)]
    Xte, yte = rd("test_batch")
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]), Xte, yte


def subset(n_tr, n_te, seed=0):                       # same seed-0 images as relational_attention_lab.py
    Xtr, ytr, Xte, yte = load_cifar10(); rng = np.random.default_rng(seed)
    it, ie = rng.permutation(len(Xtr))[:n_tr], rng.permutation(len(Xte))[:n_te]
    return Xtr[it], ytr[it], Xte[ie], yte[ie]


# ---------------------------------------------------------------- front end
def dog_kernel(s1=1.0, s2=1.2, size=5):
    ax = torch.arange(size, dtype=torch.float32) - size // 2; X, Y = torch.meshgrid(ax, ax); r2 = X * X + Y * Y
    g1 = torch.exp(-r2 / (2 * s1 * s1)) / (2 * math.pi * s1 * s1); g2 = torch.exp(-r2 / (2 * s2 * s2)) / (2 * math.pi * s2 * s2)
    k = g1 - 0.6 * g2; return (k / k.abs().sum()).view(1, 1, size, size)


def gabor_bank(n_freqs, n_oris, fmin=0.06, fmax=0.40, legacy_oris=False):
    """List of (real, imag) kernels grouped by frequency. Orientation uniform over 180 deg (legacy: 0/25/50/75 deg)."""
    cpp = [fmin * (fmax / fmin) ** (k / max(1, n_freqs - 1)) for k in range(n_freqs)] if n_freqs > 1 else [math.sqrt(fmin * fmax)]
    oris = [k * 25.0 for k in range(n_oris)] if legacy_oris else [k * 180.0 / n_oris for k in range(n_oris)]
    banks = []
    for f in cpp:
        sigma = 0.56 / f                                    # ~1 octave bandwidth
        size = int(min(31, 2 * math.ceil(2.5 * sigma) + 1)); ax = torch.arange(size, dtype=torch.float32) - size // 2
        X, Y = torch.meshgrid(ax, ax); G = torch.exp(-(X * X + Y * Y) / (2 * sigma * sigma)); R, I = [], []
        for th in oris:
            t = math.radians(th); Xp = X * math.cos(t) + Y * math.sin(t)
            r = G * torch.cos(2 * math.pi * f * Xp); r = r - r.mean() * G / G.mean()   # zero DC
            i = G * torch.sin(2 * math.pi * f * Xp)
            R.append(r / r.abs().sum()); I.append(i / i.abs().sum())
        banks.append((torch.stack(R)[:, None], torch.stack(I)[:, None], size))
    return banks, cpp, oris


class FrontEnd:
    def __init__(self, n_freqs, n_oris, legacy_oris=False, color=True):
        self.banks, self.cpp, self.oris = gabor_bank(n_freqs, n_oris, legacy_oris=legacy_oris)
        self.banks = [(r.to(dev), i.to(dev), s) for r, i, s in self.banks]; self.dog = dog_kernel().to(dev); self.color = color
        self.C = (3 if color else 1) * n_freqs * n_oris

    @torch.no_grad()
    def __call__(self, x):                               # x [B,3,32,32] in [0,1] -> [B,C,32,32]
        R, G, B = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        opp = torch.cat([(R + G + B) / 3, R - G, B - (R + G) / 2], 1) if self.color else (R + G + B) / 3
        opp = F.conv2d(F.pad(opp.reshape(-1, 1, 32, 32), (2, 2, 2, 2), mode="reflect"), self.dog)   # [B*c,1,32,32]
        outs = []
        for r, i, s in self.banks:
            p = F.pad(opp, (s // 2,) * 4, mode="reflect"); outs.append(torch.sqrt(F.conv2d(p, r) ** 2 + F.conv2d(p, i) ** 2 + 1e-8))
        y = torch.cat(outs, 1)                               # [B*c, nf*no, 32, 32]
        return y.reshape(x.size(0), -1, 32, 32)


def run_front(fe, X, bs=250):                           # streamed: full maps are never stored (15x8 colour maps would need ~30 GB)
    for s in range(0, len(X), bs): yield fe(torch.tensor(X[s:s + bs], device=dev))


# ---------------------------------------------------------------- Hebbian competitive layer (no labels)
class HebbWTA:
    """Competitive Hebbian layer (no labels).
    whiten: 0 = off, else number of PCA-whitened input dimensions (fitted on the first chunk, unsupervised)
    art_q : 0 = off, else ART-style vigilance: a sample whose best similarity is below the art_q-quantile threshold
            does not update its winner; it recruits the least-used neuron instead (keeps the code diverse)."""
    def __init__(self, C, K, seed=0, whiten=0, art_q=0.0, act="triangle", learn="hard", p=4.0):
        self.seed, self.K, self.whiten, self.art_q = seed, K, int(whiten), float(art_q)
        self.act, self.learn, self.p = act, learn, float(p)   # act: triangle | divnorm ; learn: hard (WTA) | soft (normalised activity)
        self.mu = self.sd = self.P = self.W = self.rho = None; self.usage = torch.zeros(K, device=dev)
        if not self.whiten: self._init_W(C)

    def _init_W(self, D):
        g = torch.Generator().manual_seed(self.seed); self.W = F.normalize(torch.randn(self.K, D, generator=g), dim=1).to(dev)

    def _prep(self, Y):                                  # Y [B,C,H,W] -> per-location vectors: standardised (+ PCA-whitened) + unit norm
        v = Y.permute(0, 2, 3, 1).reshape(-1, Y.size(1))
        if self.mu is None:
            self.mu, self.sd = v.mean(0), v.std(0) + 1e-6
            if self.whiten:
                z = ((v - self.mu) / self.sd)[torch.randperm(v.size(0), generator=torch.Generator().manual_seed(0))[:30000].to(dev)].double()
                S, U = torch.linalg.eigh(z.T @ z / len(z)) if hasattr(torch, "linalg") and hasattr(torch.linalg, "eigh") else torch.symeig(z.T @ z / len(z), eigenvectors=True)
                S, U = S.flip(0), U.flip(1); k = min(self.whiten, len(S)); eps = 0.1 * float(S.mean())
                self.P = (U[:, :k] / torch.sqrt(S[:k] + eps)).float(); self._init_W(k)
        v = (v - self.mu) / self.sd
        if self.P is not None: v = v @ self.P
        return F.normalize(v, dim=1)

    @torch.no_grad()
    def fit(self, make_chunks, n_chunks, epochs=2, lr0=0.05, per_img=64):
        g = torch.Generator().manual_seed(1); step = 0; total = epochs * n_chunks; recruits = 0   # CPU generator: works with every torch version
        for ep in range(epochs):
            t0 = time.time()
            for ci, Y in enumerate(make_chunks()):
                if ci % 50 == 0: print(f"      fit epoch {ep+1}/{epochs}  chunk {ci}/{n_chunks}  {time.time()-t0:.0f}s", flush=True)
                v = self._prep(Y); idx = torch.randint(0, v.size(0), (Y.size(0) * per_img,), generator=g).to(dev); v = v[idx]
                sim = v @ self.W.T; best, win = sim.max(1); lr = lr0 * (1 - step / total) + 1e-3; step += 1
                keep = torch.ones_like(best, dtype=torch.bool)
                if self.art_q > 0:                                               # vigilance test (thalamic "update" signal)
                    if self.rho is None: self.rho = float(torch.quantile(best, self.art_q)) if hasattr(torch, "quantile") else float(best.sort()[0][int(self.art_q * len(best))])
                    fail = (best < self.rho).nonzero().squeeze(1); m = min(len(fail), self.K // 8)
                    if m > 0:
                        newn = self.usage.argsort()[:m]; self.W[newn] = v[fail[:m]]; self.usage[newn] += 1; recruits += m
                    keep[fail] = False
                vk, wk = v[keep], win[keep]
                if self.learn == "soft":                                         # Hebbian with divisively normalised post-synaptic activity
                    y = self._divnorm(vk @ self.W.T); acc = y.T @ vk; cnt = y.sum(0)[:, None]
                else:
                    acc = torch.zeros_like(self.W).index_add_(0, wk, vk); cnt = torch.bincount(wk, minlength=self.K).float()[:, None]
                self.W += lr * (acc - cnt * self.W) / cnt.clamp_min(1)          # instar: move each winner toward its inputs
                self.usage = 0.98 * self.usage + cnt.squeeze(1)
                dead = cnt.squeeze(1) < 1e-3                                     # re-seed silent neurons (homeostasis)
                if self.art_q == 0 and dead.any(): self.W[dead] = v[torch.randint(0, v.size(0), (int(dead.sum()),), generator=g).to(dev)]
                if NORM_W: self.W = F.normalize(self.W, dim=1)
        if self.art_q > 0: print(f"      ART: vigilance {self.rho:.3f}, {recruits} recruitments", flush=True)

    def _divnorm(self, sim):                              # divisive normalisation across the K units at one location (sums to 1)
        r = sim.clamp_min(0) ** self.p; return r / (r.sum(1, keepdim=True) + 1e-6)

    @torch.no_grad()
    def __call__(self, Y):
        B, C, H, W = Y.shape; v = self._prep(Y)
        if self.act == "divnorm": a = self._divnorm(v @ self.W.T)
        else: d = torch.cdist(v, self.W); a = (d.mean(1, keepdim=True) - d).clamp_min(0)       # triangle activation (Coates & Ng)
        return a.reshape(B, H, W, self.K).permute(0, 3, 1, 2)


def pool(Y, q):                                         # [B,C,32,32] -> [B, C*q*q]
    return F.adaptive_avg_pool2d(Y, q).reshape(Y.size(0), -1)


def ridge(Ftr, ytr, Fte, yte, ncls=10):
    Ftr, Fte = Ftr.double(), Fte.double(); mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6; A, Bm = (Ftr - mu) / sd, (Fte - mu) / sd
    Y = torch.nn.functional.one_hot(torch.tensor(ytr, device=dev), ncls).double() * 2 - 1
    n = len(A); perm = torch.randperm(n, generator=torch.Generator().manual_seed(0)).to(dev); tr, va = perm[:int(.8 * n)], perm[int(.8 * n):]
    def solve(Aa, Yy, lam):
        if Aa.size(1) <= Aa.size(0): return _solve(Aa.T @ Aa + lam * torch.eye(Aa.size(1), device=dev, dtype=Aa.dtype), Aa.T @ Yy)
        return Aa.T @ _solve(Aa @ Aa.T + lam * torch.eye(Aa.size(0), device=dev, dtype=Aa.dtype), Yy)
    yva = torch.tensor(ytr, device=dev)[va]; best = None
    for lam in (1., 10., 100., 1e3, 1e4, 1e5):
        acc = float(((A[va] @ solve(A[tr], Y[tr], lam)).argmax(1) == yva).float().mean())
        if best is None or acc > best[0]: best = (acc, lam)
    W = solve(A, Y, best[1]); return float(((Bm @ W).argmax(1).cpu().numpy() == yte).mean()), best[1]


def evaluate(cfg, Xtr, ytr, Xte, yte, K=256, q=4):
    nf, no, legacy = cfg; t = time.time(); fe = FrontEnd(nf, no, legacy_oris=legacy); nch = math.ceil(len(Xtr) / 250)
    acc_g, _ = ridge(torch.cat([pool(c, q) for c in run_front(fe, Xtr)]), ytr, torch.cat([pool(c, q) for c in run_front(fe, Xte)]), yte)
    name = f"{nf:2d} freqs x {no} oris{' (legacy 0-75 deg)' if legacy else ''}"
    print(f"  {name:34s} channels {fe.C:4d} | Gabor only        acc {acc_g:.3f}  ({time.time()-t:.0f}s)", flush=True)
    t = time.time(); h = HebbWTA(fe.C, K); h.fit(lambda: run_front(fe, Xtr), nch)
    acc_h, _ = ridge(torch.cat([pool(h(c), q) for c in run_front(fe, Xtr)]), ytr, torch.cat([pool(h(c), q) for c in run_front(fe, Xte)]), yte)
    print(f"  {'':34s}               | + Hebbian WTA K={K} acc {acc_h:.3f}  ({time.time()-t:.0f}s)", flush=True)
    return acc_g, acc_h



# ---------------------------------------------------------------- layer 2 (competitive Hebbian on the 3x3 neighbourhood of layer 1)
class TwoLayer:
    """front end -> L1 Hebbian WTA (K1 per location, 32x32) -> 2x2 avg pool (16x16) -> L2 on 3x3 neighbourhoods (K1*9 inputs).
    L2 is either Hebbian WTA (learned) or the same units with random, fixed centres (control). No labels anywhere."""
    def __init__(self, nf, no, K1, K2, bs=100):
        self.p1 = int(os.environ.get("P1", 2)); self.ep = int(os.environ.get("EPOCHS", 2)); self.per = int(os.environ.get("PER_IMG", 64))   # LIGHT: P1=4 EPOCHS=1 PER_IMG=32
        self.fe = FrontEnd(nf, no); self.l1 = HebbWTA(self.fe.C, K1, seed=0); self.K1, self.K2, self.bs = K1, K2, bs
        self.l2h = HebbWTA(K1 * 9, K2, seed=1); self.l2r = HebbWTA(K1 * 9, K2, seed=2)   # l2r keeps its random centres
    def l1_maps(self, X):
        for s in range(0, len(X), self.bs):
            yield F.avg_pool2d(self.l1(self.fe(torch.tensor(X[s:s + self.bs], device=dev))), self.p1)    # [B,K1,32/p1,32/p1]
    @staticmethod
    def nbhd(Y):                                                          # [B,K1,16,16] -> [B,K1*9,16,16]
        B, C, H, W = Y.shape; return F.unfold(Y, 3, padding=1).reshape(B, C * 9, H, W)
    def fit(self, Xtr):
        n = math.ceil(len(Xtr) / self.bs); t = time.time()
        self.l1.fit(lambda: run_front(self.fe, Xtr, self.bs), n, epochs=self.ep, per_img=self.per); print(f"    L1 Hebbian WTA learned ({time.time()-t:.0f}s)", flush=True); t = time.time()
        self.l2h.fit(lambda: (self.nbhd(y) for y in self.l1_maps(Xtr)), n, epochs=self.ep, per_img=self.per); print(f"    L2 Hebbian WTA learned ({time.time()-t:.0f}s)", flush=True)
        next(iter([self.l2r(self.nbhd(next(self.l1_maps(Xtr[:self.bs]))))]))      # sets the random layer's input statistics (no learning)
    def features(self, X, q=4):
        out = {"L1": [], "L2h": [], "L2r": []}; t0 = time.time(); n = math.ceil(len(X) / self.bs)
        for ci, y in enumerate(self.l1_maps(X)):
            if ci % 50 == 0: print(f"      features chunk {ci}/{n}  {time.time()-t0:.0f}s", flush=True)
            z = self.nbhd(y); out["L1"].append(pool(y, q)); out["L2h"].append(pool(self.l2h(z), q)); out["L2r"].append(pool(self.l2r(z), q))
        return {k: torch.cat(v) for k, v in out.items()}


def run_layer2(Xtr, ytr, Xte, yte, nf=3, no=8, K1=256, K2=256):
    t = time.time(); m = TwoLayer(nf, no, K1, K2); print("    building / learning (no labels)...", flush=True); m.fit(Xtr); Ftr, Fte = m.features(Xtr), m.features(Xte)
    print(f"    features ready ({time.time()-t:.0f}s)", flush=True)
    rows = (("L1 only (Hebbian WTA, K1)", ["L1"]), ("L2 random centres (control)", ["L2r"]), ("L2 Hebbian WTA (learned)", ["L2h"]),
            ("L1 + L2 random (concat)", ["L1", "L2r"]), ("L1 + L2 Hebbian (concat)", ["L1", "L2h"]))
    for name, keys in rows:
        t = time.time(); acc, lam = ridge(torch.cat([Ftr[k] for k in keys], 1), ytr, torch.cat([Fte[k] for k in keys], 1), yte)
        print(f"  {name:32s} dims {sum(Ftr[k].shape[1] for k in keys):5d}  acc {acc:.3f}  ({time.time()-t:.0f}s)", flush=True)


def run_layer2b(Xtr, ytr, Xte, yte, nf=3, no=8, K1=256, K2=256, wdim=512, art_q=0.2):
    """Controls: L1 learned vs random; L2 learned vs random, raw vs PCA-whitened, and whitened + ART vigilance."""
    m = TwoLayer(nf, no, K1, K2); n = math.ceil(len(Xtr) / m.bs); t = time.time()
    print("    L1 Hebbian WTA (no labels)", flush=True); m.l1.fit(lambda: run_front(m.fe, Xtr, m.bs), n, epochs=m.ep, per_img=m.per)
    l1r = HebbWTA(m.fe.C, K1, seed=5)                                                     # L1 random centres (control)
    L2 = {"L2 random, raw": HebbWTA(K1 * 9, K2, seed=2), "L2 Hebbian, raw": HebbWTA(K1 * 9, K2, seed=1),
          "L2 random, whitened": HebbWTA(K1 * 9, K2, seed=2, whiten=wdim), "L2 Hebbian, whitened": HebbWTA(K1 * 9, K2, seed=1, whiten=wdim),
          "L2 Hebbian, whitened + ART": HebbWTA(K1 * 9, K2, seed=1, whiten=wdim, art_q=art_q)}
    first = m.nbhd(next(m.l1_maps(Xtr[:m.bs])))
    for name, h in L2.items():
        h(first)                                                                          # sets input statistics / whitening (unsupervised)
        if "Hebbian" in name: print("    learning", name, flush=True); h.fit(lambda: (m.nbhd(y) for y in m.l1_maps(Xtr)), n, epochs=m.ep, per_img=m.per)
    print(f"    all layers ready ({time.time()-t:.0f}s); computing features", flush=True)
    def feats(X):
        out = {k: [] for k in ["L1 Hebbian", "L1 random"] + list(L2)}
        for s_ in range(0, len(X), m.bs):
            c = m.fe(torch.tensor(X[s_:s_ + m.bs], device=dev)); y = F.avg_pool2d(m.l1(c), m.p1); z = m.nbhd(y)
            out["L1 Hebbian"].append(pool(y, 4)); out["L1 random"].append(pool(F.avg_pool2d(l1r(c), m.p1), 4))
            for k, h in L2.items(): out[k].append(pool(h(z), 4))
        return {k: torch.cat(v) for k, v in out.items()}
    Ftr, Fte = feats(Xtr), feats(Xte); print(f"    features ready ({time.time()-t:.0f}s)", flush=True)
    rows = [("L1 random centres (control)", ["L1 random"]), ("L1 Hebbian WTA", ["L1 Hebbian"])] + [("L1 + " + k, ["L1 Hebbian", k]) for k in L2]
    for name, keys in rows:
        t = time.time(); acc, lam = ridge(torch.cat([Ftr[k] for k in keys], 1), ytr, torch.cat([Fte[k] for k in keys], 1), yte)
        print(f"  {name:36s} dims {sum(Ftr[k].shape[1] for k in keys):5d}  acc {acc:.3f}  ({time.time()-t:.0f}s)", flush=True)


def run_l1curve(Xtr, ytr, Xte, yte, nf=3, no=8, K=128, epochs=(0, 1, 2, 4, 8), p=4.0):
    """Accuracy during learning (epoch 0 = random centres) for: triangle + hard WTA, divnorm + hard WTA, divnorm + soft (normalised) Hebbian."""
    fe = FrontEnd(nf, no); bs = 100; n = math.ceil(len(Xtr) / bs)
    for act, learn in (("triangle", "hard"), ("divnorm", "hard"), ("divnorm", "soft")):
        h = HebbWTA(fe.C, K, seed=0, act=act, learn=learn, p=p); done = 0; line = []
        h(fe(torch.tensor(Xtr[:bs], device=dev)))                                            # input statistics
        for e in epochs:
            if e > done:
                h.fit(lambda: run_front(fe, Xtr, bs), n, epochs=e - done, per_img=64); done = e
            Ftr = torch.cat([pool(h(c), 4) for c in run_front(fe, Xtr, bs)]); Fte = torch.cat([pool(h(c), 4) for c in run_front(fe, Xte, bs)])
            acc, _ = ridge(Ftr, ytr, Fte, yte); line.append(f"ep{e}:{acc:.3f}")
            print(f"  act={act:8s} learn={learn:4s} after {e} epochs  acc {acc:.3f}", flush=True)
        print(f"  ==> {act}/{learn}: " + "  ".join(line), flush=True)


# ---------------------------------------------------------------- trace rule (VisNet / Foldiak): associate successive transformed views
def make_views(x, T, rng):
    """T views of a batch: view 0 = original, then random shift (+-3 px), horizontal flip and slight zoom (same params for the batch)."""
    out = [x]
    for _ in range(T - 1):
        v = x
        if rng.random() < 0.5: v = v.flip(3)
        if rng.random() < 0.3:
            z = 1.0 + 0.15 * rng.random(); s_ = int(round(32 * z)); v = F.interpolate(v, size=(s_, s_), mode="bilinear", align_corners=False)
            o = (s_ - 32) // 2; v = v[:, :, o:o + 32, o:o + 32]
        dy, dx = rng.integers(-3, 4, 2); v = F.pad(v, (3, 3, 3, 3), mode="reflect")[:, :, 3 + dy:35 + dy, 3 + dx:35 + dx]
        out.append(v)
    return out


def shifted_flipped(X):                                   # test-time transformation for the invariance check
    x = torch.tensor(X).flip(3); return F.pad(x, (3, 3, 3, 3), mode="reflect")[:, :, 6:38, 6:38].numpy()


def fit_trace(m, h, Xtr, eta=0.8, T=4, epochs=1, lr0=0.05, per_img=64):
    """Soft competitive trace learning on L2: y = divnorm(sim), trace ybar_t = (1-eta) y_t + eta ybar_{t-1},
    dw_k = lr * sum_i ybar_ik (x_i - w_k) / sum_i ybar_ik, (no |w|=1 normalisation unless NORM_W=1).  eta = 0 -> plain soft Hebbian (no trace)."""
    rng = np.random.default_rng(3); g = torch.Generator().manual_seed(1); n = math.ceil(len(Xtr) / m.bs); step = 0; total = epochs * n
    for ep in range(epochs):
        t0 = time.time()
        for ci, s_ in enumerate(range(0, len(Xtr), m.bs)):
            if ci % 50 == 0: print(f"      trace eta={eta} epoch {ep+1}/{epochs} chunk {ci}/{n}  {time.time()-t0:.0f}s", flush=True)
            x = torch.tensor(Xtr[s_:s_ + m.bs], device=dev); vs = make_views(x, T, rng); loc = None; ybar = None
            acc = torch.zeros_like(h.W); cnt = torch.zeros(h.K, 1, device=dev)
            for v in vs:
                z = m.nbhd(F.avg_pool2d(m.l1(m.fe(v)), m.p1)); u = h._prep(z)
                if loc is None: loc = torch.randint(0, u.size(0), (x.size(0) * per_img,), generator=g).to(dev)   # same neurons (positions) across the sequence
                u = u[loc]; y = h._divnorm(u @ h.W.T)
                ybar = y if ybar is None else (1 - eta) * y + eta * ybar
                acc += ybar.T @ u; cnt += ybar.sum(0)[:, None]
            lr = lr0 * (1 - step / total) + 1e-3; step += 1
            h.W += lr * (acc - cnt * h.W) / cnt.clamp_min(1e-6)
            if NORM_W: h.W = F.normalize(h.W, dim=1)


def ridge_multi(Ftr, ytr, tests, ncls=10):
    Ftr = Ftr.double(); mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6; A = (Ftr - mu) / sd
    Y = torch.nn.functional.one_hot(torch.tensor(ytr, device=dev), ncls).double() * 2 - 1
    n = len(A); perm = torch.randperm(n, generator=torch.Generator().manual_seed(0)).to(dev); tr, va = perm[:int(.8 * n)], perm[int(.8 * n):]
    def solve(Aa, Yy, lam):
        if Aa.size(1) <= Aa.size(0): return _solve(Aa.T @ Aa + lam * torch.eye(Aa.size(1), device=dev, dtype=Aa.dtype), Aa.T @ Yy)
        return Aa.T @ _solve(Aa @ Aa.T + lam * torch.eye(Aa.size(0), device=dev, dtype=Aa.dtype), Yy)
    yva = torch.tensor(ytr, device=dev)[va]; best = None
    for lam in (1., 10., 100., 1e3, 1e4, 1e5):
        a = float(((A[va] @ solve(A[tr], Y[tr], lam)).argmax(1) == yva).float().mean())
        if best is None or a > best[0]: best = (a, lam)
    W = solve(A, Y, best[1])
    return [float(((((Fte.double() - mu) / sd) @ W).argmax(1).cpu().numpy() == yte).mean()) for Fte, yte in tests]


def run_trace(Xtr, ytr, Xte, yte, nf=3, no=8, K1=256, K2=256, eta=0.8, T=4, p=4.0):
    m = TwoLayer(nf, no, K1, K2); n = math.ceil(len(Xtr) / m.bs); t = time.time()
    print("    L1 Hebbian WTA (no labels)", flush=True); m.l1.fit(lambda: run_front(m.fe, Xtr, m.bs), n, epochs=m.ep, per_img=m.per)
    first = m.nbhd(next(m.l1_maps(Xtr[:m.bs])))
    L2 = {"L2 random, triangle": HebbWTA(K1 * 9, K2, seed=2),
          "L2 random, divnorm": HebbWTA(K1 * 9, K2, seed=2, act="divnorm", p=p),
          "L2 soft Hebbian, no trace": HebbWTA(K1 * 9, K2, seed=1, act="divnorm", p=p),
          f"L2 soft Hebbian + TRACE eta={eta}": HebbWTA(K1 * 9, K2, seed=1, act="divnorm", p=p)}
    for name, h in L2.items():
        h(first)
        if "no trace" in name: fit_trace(m, h, Xtr, eta=0.0, T=T, epochs=m.ep, per_img=m.per)
        if "TRACE" in name: fit_trace(m, h, Xtr, eta=eta, T=T, epochs=m.ep, per_img=m.per)
    print(f"    layers ready ({time.time()-t:.0f}s); computing features (clean test + shifted/flipped test)", flush=True)
    Xsf = shifted_flipped(Xte)
    def feats(X):
        out = {k: [] for k in ["L1"] + list(L2)}
        for s_ in range(0, len(X), m.bs):
            y = F.avg_pool2d(m.l1(m.fe(torch.tensor(X[s_:s_ + m.bs], device=dev))), m.p1); z = m.nbhd(y); out["L1"].append(pool(y, 4))
            for k, h in L2.items(): out[k].append(pool(h(z), 4))
        return {k: torch.cat(v) for k, v in out.items()}
    Ftr, Fte, Fsf = feats(Xtr), feats(Xte), feats(Xsf); print(f"    features ready ({time.time()-t:.0f}s)", flush=True)
    print(f"  {'':42s} {'clean':>7s} {'shift+flip':>10s}", flush=True)
    for name, keys in [("L1 only", ["L1"])] + [("L1 + " + k, ["L1", k]) for k in L2]:
        a, b = ridge_multi(torch.cat([Ftr[k] for k in keys], 1), ytr, [(torch.cat([Fte[k] for k in keys], 1), yte), (torch.cat([Fsf[k] for k in keys], 1), yte)])
        print(f"  {name:42s} {a:7.3f} {b:10.3f}", flush=True)


# ---------------------------------------------------------------- VisNet-like stack: one stream per frequency, every layer 32x32, 7x7 receptive fields
class LocalLayer:
    """32x32 layer, K neurons per position, each with a 7x7 receptive field on the previous layer (all its channels).
    shared=False: every neuron has its own weights (VisNet); shared=True: weights shared over positions (convolution).
    Learning: hard competitive Hebbian (instar, no weight normalisation) among the K neurons of a position. No labels."""
    def __init__(self, C, K, rf=7, shared=False, act="triangle", p=4.0, seed=0, rule="hard"):
        self.C, self.K, self.rf, self.shared, self.act, self.p, self.rule = C, K, rf, shared, act, p, rule; self.D = C * rf * rf; self.L = 32 * 32
        g = torch.Generator().manual_seed(seed); shape = (self.K, self.D) if shared else (self.L, self.K, self.D)
        self.W = F.normalize(torch.randn(*shape, generator=g), dim=-1).to(dev); self.mu = self.sd = None
    def _patches(self, Y):                                # [B,C,32,32] -> [B, L, D], standardised, unit norm
        P = F.unfold(Y, self.rf, padding=self.rf // 2).transpose(1, 2)
        if self.mu is None: self.mu, self.sd = P.reshape(-1, self.D).mean(0), P.reshape(-1, self.D).std(0) + 1e-6
        return F.normalize((P - self.mu) / self.sd, dim=2)
    def _sim(self, P):                                    # [B,L,K]
        return P @ self.W.T if self.shared else torch.einsum("bld,lkd->blk", P, self.W)
    def _act(self, P, sim):
        if self.act == "divnorm": r = sim.clamp_min(0) ** self.p; return r / (r.sum(2, keepdim=True) + 1e-6)
        if self.act == "l2": r = sim.clamp_min(0); return r / (r.norm(dim=2, keepdim=True) + 1e-6)                     # L2 over the K units of a position
        if self.act == "minmax":                                                                                       # VisNet: whole layer to [0,1], per image
            lo = sim.amin((1, 2), keepdim=True) if hasattr(sim, "amin") else sim.min(2, keepdim=True)[0].min(1, keepdim=True)[0]
            hi = sim.amax((1, 2), keepdim=True) if hasattr(sim, "amax") else sim.max(2, keepdim=True)[0].max(1, keepdim=True)[0]
            return (sim - lo) / (hi - lo + 1e-6)
        wn = (self.W ** 2).sum(-1); d = (1.0 + (wn if self.shared else wn[None]) - 2 * sim).clamp_min(0).sqrt()   # |x| = 1
        return (d.mean(2, keepdim=True) - d).clamp_min(0)
    @torch.no_grad()
    def __call__(self, Y):
        P = self._patches(Y); a = self._act(P, self._sim(P)); return a.transpose(1, 2).reshape(Y.size(0), self.K, 32, 32)
    @torch.no_grad()
    def learn(self, Y, lr):
        P = self._patches(Y); sim = self._sim(P)
        if self.rule == "soft": oh = self._act(P, sim)                     # Hebbian weighted by the (normalised) post-synaptic activity
        else: oh = F.one_hot(sim.argmax(2), self.K).float()               # hard winner-take-all  [B,L,K]
        if self.shared: acc = torch.einsum("blk,bld->kd", oh, P); cnt = oh.sum((0, 1))[:, None]
        else: acc = torch.einsum("blk,bld->lkd", oh, P); cnt = oh.sum(0)[..., None]
        self.W += lr * (acc - cnt * self.W) / (cnt.clamp_min(1) if self.rule == "hard" else cnt.clamp_min(1e-6))
        if NORM_W: self.W = F.normalize(self.W, dim=-1)


class VisNetStack:
    def __init__(self, n_freqs=3, n_oris=8, K=32, n_layers=2, shared=False, act="triangle", seed=0, rule="hard"):
        self.banks = [FrontEnd(1, n_oris) for _ in range(n_freqs)]
        cpp = [0.06 * (0.40 / 0.06) ** (k / max(1, n_freqs - 1)) for k in range(n_freqs)]
        for fe, f in zip(self.banks, cpp): fe.banks, fe.cpp, fe.oris = [(r.to(dev), i.to(dev), z) for r, i, z in gabor_bank(1, n_oris, fmin=f, fmax=f)[0]], [f], fe.oris
        C0 = 3 * n_oris
        self.layers = [[LocalLayer(C0 if l == 0 else K, K, shared=shared, act=act, seed=seed + 10 * l + s, rule=rule) for l in range(n_layers)] for s in range(n_freqs)]
    def run(self, x, upto=None):                          # -> list over streams of list over layers of maps
        out = []
        for fe, stack in zip(self.banks, self.layers):
            y = fe(x); maps = []
            for l, layer in enumerate(stack[:upto]): y = layer(y); maps.append(y)
            out.append(maps)
        return out
    def fit(self, X, bs=50, lr=0.05, epochs=1):
        n_layers = len(self.layers[0])
        for l in range(n_layers):                           # greedy, layer by layer
            t = time.time(); steps = epochs * math.ceil(len(X) / bs); st = 0
            for ep in range(epochs):
                for s_ in range(0, len(X), bs):
                    x = torch.tensor(X[s_:s_ + bs], device=dev); lr_t = lr * (1 - st / steps) + 1e-3; st += 1
                    for fe, stack in zip(self.banks, self.layers):
                        y = fe(x)
                        for layer in stack[:l]: y = layer(y)
                        stack[l].learn(y, lr_t)
            print(f"      layer {l+1} learned in all streams ({time.time()-t:.0f}s)", flush=True)
    def features(self, X, bs=50, q=4):
        F_ = []
        for s_ in range(0, len(X), bs):
            maps = self.run(torch.tensor(X[s_:s_ + bs], device=dev)); F_.append(torch.cat([pool(m, q) for st in maps for m in st], 1))
        return torch.cat(F_)


def run_visnet(Xtr, ytr, Xte, yte, nf=3, no=8, K=32, n_layers=2, act="triangle"):
    print(f"  streams {nf} (one per frequency), layers {n_layers} x 32x32, 7x7 RFs, K={K} neurons per position, activation {act}", flush=True)
    for shared in (False, True):
        for learned in (False, True):
            t = time.time(); net = VisNetStack(nf, no, K, n_layers, shared=shared, act=act)
            net.run(torch.tensor(Xtr[:50], device=dev))                                   # input statistics
            if learned: net.fit(Xtr)
            acc, _ = ridge(net.features(Xtr), ytr, net.features(Xte), yte)
            print(f"  {'shared (conv)' if shared else 'own weights (VisNet)':22s} {'Hebbian' if learned else 'random':8s} acc {acc:.3f}  ({time.time()-t:.0f}s)", flush=True)


def run_norms(Xtr, ytr, Xte, yte, K=32, n_layers=2, acts=("triangle", "minmax", "l2", "divnorm")):
    """VisNet structure (own weights, 32x32, 7x7 RFs, one stream per frequency). For each activation normalisation:
    random weights vs Hebbian learning weighted by that normalised activity (no weight normalisation)."""
    print(f"  VisNet structure: 3 frequency streams, {n_layers} layers of 32x32, 7x7 RFs, own weights, K={K}", flush=True)
    print(f"  {'activation':10s} {'random':>8s} {'Hebbian':>8s} {'gain':>7s}", flush=True); rows = []
    for act in acts:
        r = []
        for learned in (False, True):
            net = VisNetStack(3, 8, K, n_layers, shared=False, act=act, rule="soft"); net.run(torch.tensor(Xtr[:50], device=dev))
            if learned: net.fit(Xtr)
            r.append(ridge(net.features(Xtr), ytr, net.features(Xte), yte)[0])
        print(f"  {act:10s} {r[0]:8.3f} {r[1]:8.3f} {r[1]-r[0]:+7.3f}", flush=True); rows.append((act, *r))
    best = max(rows, key=lambda t: t[2]); print(f"  best Hebbian: {best[0]} ({best[2]:.3f})", flush=True)

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "sweep"
    n_tr = int(sys.argv[2]) if len(sys.argv) > 2 else 20000; n_te = int(sys.argv[3]) if len(sys.argv) > 3 else 5000
    print("device", dev, "| torch", torch.__version__, "| weight normalisation after Hebbian update:", "ON" if NORM_W else "OFF", flush=True); t = time.time(); Xtr, ytr, Xte, yte = subset(n_tr, n_te); print(f"CIFAR-10 {Xtr.shape} / {Xte.shape} ({time.time()-t:.0f}s); chance 0.10", flush=True)
    if mode == "sweep":
        K = int(os.environ.get("K", 256))
        for cfg in ((3, 4, True), (3, 8, False), (6, 8, False), (15, 8, False)):
            evaluate(cfg, Xtr, ytr, Xte, yte, K=K)
            if dev.type == "cuda": torch.cuda.empty_cache()
    elif mode == "layer2":                                    # python minivisnet.py layer2 N_TRAIN N_TEST [NF NO K1 K2]
        if os.environ.get("LIGHT") == "1": os.environ.setdefault("P1", "4"); os.environ.setdefault("EPOCHS", "1"); os.environ.setdefault("PER_IMG", "32")
        a = [int(v) for v in sys.argv[4:8]] or [3, 8, 256, 256]
        print(f"Gabor {a[0]}x{a[1]}, K1={a[2]}, K2={a[3]}, L2 grid {32 // int(os.environ.get('P1', 2))}x{32 // int(os.environ.get('P1', 2))}, epochs {os.environ.get('EPOCHS', 2)}", flush=True)
        run_layer2(Xtr, ytr, Xte, yte, *a)
    elif mode == "layer2b":                                   # python minivisnet.py layer2b N_TRAIN N_TEST [NF NO K1 K2]  (env WDIM, ART_Q)
        if os.environ.get("LIGHT") == "1": os.environ.setdefault("P1", "4"); os.environ.setdefault("EPOCHS", "1"); os.environ.setdefault("PER_IMG", "32")
        a = [int(v) for v in sys.argv[4:8]] or [3, 8, 256, 256]; print(f"Gabor {a[0]}x{a[1]}, K1={a[2]}, K2={a[3]}, whiten dims {os.environ.get('WDIM', 512)}, ART quantile {os.environ.get('ART_Q', 0.2)}", flush=True)
        run_layer2b(Xtr, ytr, Xte, yte, *a, wdim=int(os.environ.get("WDIM", 512)), art_q=float(os.environ.get("ART_Q", 0.2)))
    elif mode == "l1curve":                                   # python minivisnet.py l1curve N_TRAIN N_TEST [K]   (env P = divnorm exponent)
        K = int(sys.argv[4]) if len(sys.argv) > 4 else 128; print(f"L1 learning curves, Gabor 3x8, K={K}, divnorm exponent {os.environ.get('P', 4)}", flush=True)
        run_l1curve(Xtr, ytr, Xte, yte, K=K, p=float(os.environ.get("P", 4)))
    elif mode == "trace":                                     # python minivisnet.py trace N_TRAIN N_TEST [NF NO K1 K2]  (env ETA, T_VIEWS, P, LIGHT)
        if os.environ.get("LIGHT") == "1": os.environ.setdefault("P1", "4"); os.environ.setdefault("EPOCHS", "1"); os.environ.setdefault("PER_IMG", "32")
        a = [int(v) for v in sys.argv[4:8]] or [3, 8, 256, 256]; eta = float(os.environ.get("ETA", 0.8)); T = int(os.environ.get("T_VIEWS", 4))
        print(f"Trace test: Gabor {a[0]}x{a[1]}, K1={a[2]}, K2={a[3]}, eta={eta}, {T} views per image, divnorm exponent {os.environ.get('P', 4)}", flush=True)
        run_trace(Xtr, ytr, Xte, yte, *a, eta=eta, T=T, p=float(os.environ.get("P", 4)))
    elif mode == "visnet":                                    # python minivisnet.py visnet N_TRAIN N_TEST [K N_LAYERS]  (env ACT=triangle|divnorm)
        K = int(sys.argv[4]) if len(sys.argv) > 4 else 32; nl = int(sys.argv[5]) if len(sys.argv) > 5 else 2
        run_visnet(Xtr, ytr, Xte, yte, K=K, n_layers=nl, act=os.environ.get("ACT", "triangle"))
    elif mode == "norms":                                     # python minivisnet.py norms N_TRAIN N_TEST [K N_LAYERS]
        K = int(sys.argv[4]) if len(sys.argv) > 4 else 32; nl = int(sys.argv[5]) if len(sys.argv) > 5 else 2
        run_norms(Xtr, ytr, Xte, yte, K=K, n_layers=nl)
    elif mode == "tokens":                                    # 8x8 token maps of the Hebbian layer, for relational_attention_lab.py maps (PATCH=1)
        nf, no, K = int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]); fe = FrontEnd(nf, no)
        h = HebbWTA(fe.C, K); h.fit(lambda: run_front(fe, Xtr), math.ceil(len(Xtr) / 250))
        Mtr = torch.cat([F.adaptive_avg_pool2d(h(c), 8).cpu() for c in run_front(fe, Xtr)]).half().numpy(); Mte = torch.cat([F.adaptive_avg_pool2d(h(c), 8).cpu() for c in run_front(fe, Xte)]).half().numpy()
        out = f"mini_tokens_{nf}x{no}_K{K}.npz"; np.savez(out, Mtr=Mtr, Mte=Mte, ytr=ytr, yte=yte); print("saved", out, Mtr.shape, flush=True)

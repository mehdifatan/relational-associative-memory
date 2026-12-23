"""Hierarchical competitive learning (SOM or k-means), up to 4 layers, no labels except the ridge read-out.

usage: python som_net.py TAG [--input gabor|pixels] [--mode som|kmeans] [--tpool 0|1] [--layers 4] [--units 400,256,256,256]
                               [--n-train 50000] [--n-test 10000] [--samples 200000] [--epochs 15] [--seed 0] [--data-dir ./data]

Each layer: patches of the previous map -> K units on a sqrt(K) x sqrt(K) grid, learned by batch SOM
(neighbourhood width shrinking from grid/4 to 0.5; mode kmeans = no neighbourhood) on randomly sampled patches.
Weights are prototype vectors (centres), so their size is bounded by the data: no gain growth, and units compete for patches.
Code of a patch: "triangle" activation, max(0, mean distance - distance to unit) (Coates & Ng 2011), soft and sparse.
--tpool 1: each unit's response is averaged with its 3 x 3 neighbours on the SOM grid (complex-cell-like invariance; SOM only).
Read-out after every layer: responses pooled to 2 x 2 quadrants, ridge (labels used only here); also all layers together.
Writes results/som_TAG.csv (one row per layer and one for all layers).
"""
import os, sys, time, csv, argparse, math
import numpy as np, torch, torch.nn.functional as F
import gabor_items as G

ap = argparse.ArgumentParser()
ap.add_argument("tag"); ap.add_argument("--input", default="gabor", choices=["gabor", "pixels"]); ap.add_argument("--mode", default="som", choices=["som", "kmeans"])
ap.add_argument("--tpool", type=int, default=0); ap.add_argument("--layers", type=int, default=4); ap.add_argument("--units", default="400,256,256,256")
ap.add_argument("--n-train", type=int, default=50000); ap.add_argument("--n-test", type=int, default=10000); ap.add_argument("--samples", type=int, default=200000)
ap.add_argument("--epochs", type=int, default=15); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--data-dir", default="./data")
ap.add_argument("--bs", type=int, default=250, help="images per encoding batch")
ap.add_argument("--white", type=int, default=0, help="1: ZCA-whiten the patches of every layer (Euclidean after whitening = Mahalanobis distance with the data covariance); "
                "0: per-dimension standardisation only (diagonal). Pixel layer 1 is always whitened.")
ap.add_argument("--proto", default="learn", choices=["learn", "patches", "gauss"], help="learn: SOM / k-means; controls without learning: "
                "patches = the random patches that learning would start from (same seed, same patches); gauss = random directions with the norms of those patches")
ap.add_argument("--save-feats", default="", help="prefix: save the layer-1 read-out features as PREFIX_train.npy / PREFIX_test.npy")
a = ap.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed); dev = G.dev; t0 = time.time()
log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)
UNITS = [int(u) for u in a.units.split(",")]; UNITS += [UNITS[-1]] * (a.layers - len(UNITS))
# patch size, pooling after the layer (map size in brackets for gabor 16 x 16 / pixels 32 x 32)
CFG = {"gabor": [(3, 2), (3, 1), (3, 1), (3, 1)],     # 16 -> 14 -> pool 7 -> 5 -> 3 -> 1
       "pixels": [(6, 3), (3, 1), (3, 1), (3, 1)]}    # 32 -> 27 -> pool 9 -> 7 -> 5 -> 3

# ------------------------------------------------------------------ data and layer 0
Xtr, ytr, Xte, yte = G.load_cifar10(a.data_dir)
Xtr, ytr, Xte, yte = Xtr[:a.n_train], np.asarray(ytr[:a.n_train]), Xte[:a.n_test], np.asarray(yte[:a.n_test])
f = lambda X: torch.tensor(X).permute(0, 3, 1, 2).float() / 255.0
Xtr, Xte = f(Xtr), f(Xte)
if a.input == "gabor":                                   # same front end as the best model (6 frequencies x 8 orientations x 3 opponent channels)
    Mtr = G.gabor_maps(Xtr, 16, n_freqs=6, fmin=0.04, fmax=0.45, dtype=torch.half); Mte = G.gabor_maps(Xte, 16, n_freqs=6, fmin=0.04, fmax=0.45, dtype=torch.half)
    for M_ in (Mtr, Mte):                                # in place, in chunks (60,000 x 144 x 16 x 16 in float would need ~9 GB)
        for s_ in range(0, len(M_), 2000): M_[s_:s_ + 2000] = torch.log1p(M_[s_:s_ + 2000].float() * 10).half()
else:
    Mtr, Mte = Xtr.half(), Xte.half()
del Xtr, Xte
log(f"input {a.input}: maps {tuple(Mtr.shape[1:])}")

def quad(Fm):                                            # read-out features: responses pooled to 2 x 2 quadrants
    return F.adaptive_avg_pool2d(Fm.float(), 2).reshape(len(Fm), -1)

def patches(Mb, p):                                      # [B,C,H,W] -> [B, L, C*p*p]
    return F.unfold(Mb, p).transpose(1, 2)

class Layer:
    def __init__(self, K, p, first_pixels):
        self.K, self.p, self.g = K, p, int(round(math.sqrt(K))); self.first_pixels = first_pixels
        assert self.g * self.g == K, "units must be a square number"
        gy, gx = torch.meshgrid(torch.arange(self.g), torch.arange(self.g), indexing="ij")
        self.pos = torch.stack([gy.flatten(), gx.flatten()], 1).float().to(dev)
    def prep(self, P):                                   # P: [n, D] float on dev
        if self.first_pixels:                            # per-patch brightness/contrast normalisation, then ZCA whitening
            P = (P - P.mean(1, keepdim=True)) / (P.var(1, keepdim=True) + 10.0 / 255 ** 2 * P.size(1)).sqrt()
            return (P - self.mu) @ self.Wz
        P = (P - self.mu) / self.sd
        return P @ self.Wz if a.white else P
    def fit(self, M):
        n_img, C, H, W = M.shape; L = (H - self.p + 1) * (W - self.p + 1); per = max(1, a.samples // n_img + 1)
        idx = torch.randperm(n_img)[: min(n_img, a.samples)]
        S = []
        for s in range(0, len(idx), 1000):
            Pb = patches(M[idx[s:s + 1000]].to(dev).float(), self.p)
            j = torch.randint(0, L, (Pb.size(0), per), device=dev)
            S.append(torch.gather(Pb, 1, j.unsqueeze(-1).expand(-1, -1, Pb.size(2))).reshape(-1, Pb.size(2)))
        S = torch.cat(S)[: a.samples]
        if self.first_pixels:
            Sn = (S - S.mean(1, keepdim=True)) / (S.var(1, keepdim=True) + 10.0 / 255 ** 2 * S.size(1)).sqrt()
            self.mu = Sn.mean(0); C_ = torch.cov((Sn - self.mu).t()); e, V = torch.linalg.eigh(C_.double())
            self.Wz = (V @ torch.diag(1.0 / torch.sqrt(e.clamp_min(0) + 0.1)) @ V.t()).float()
        else:
            self.mu = S.mean(0); self.sd = S.std(0) + 1e-3
            if a.white:                                  # on standardised patches (unit variance per dimension): eps 0.1 as for pixels
                Sz = (S - self.mu) / self.sd; e, V = torch.linalg.eigh(torch.cov(Sz.t()).double())
                self.Wz = (V @ torch.diag(1.0 / torch.sqrt(e.clamp_min(0) + 0.1)) @ V.t()).float(); del Sz
        S = self.prep(S); n, D = S.shape
        Wc = S[torch.randperm(n, device=dev)[: self.K]].clone()
        if a.proto != "learn":                           # controls: no learning at all
            if a.proto == "gauss": R_ = torch.randn_like(Wc); Wc = R_ / R_.norm(dim=1, keepdim=True) * Wc.norm(dim=1, keepdim=True)
            self.Wc = Wc; log(f"   control: prototypes = {a.proto}, no learning"); return
        s0, s1 = (self.g / 4.0 if a.mode == "som" else 0.0), (0.5 if a.mode == "som" else 0.0)
        for e in range(a.epochs):
            sig = s0 * (s1 / s0) ** (e / max(1, a.epochs - 1)) if s0 > 0 else 0.0
            Hm = torch.exp(-torch.cdist(self.pos, self.pos) ** 2 / (2 * sig ** 2)) if sig > 0 else torch.eye(self.K, device=dev)
            Sb = torch.zeros(self.K, D, device=dev); nb = torch.zeros(self.K, device=dev); w2 = (Wc ** 2).sum(1)
            for s in range(0, n, 8192):
                x = S[s:s + 8192]; b = ((x ** 2).sum(1, keepdim=True) - 2 * x @ Wc.t() + w2).argmin(1)
                Sb.index_add_(0, b, x); nb.index_add_(0, b, torch.ones_like(b, dtype=torch.float))
            num, den = Hm @ Sb, Hm @ nb
            dead = den < 1e-6
            Wc = torch.where(dead.unsqueeze(1), S[torch.randint(0, n, (self.K,), device=dev)], num / den.clamp_min(1e-6).unsqueeze(1))
            if e in (0, a.epochs - 1): log(f"   epoch {e + 1}/{a.epochs}: sigma {sig:.2f}, units unused {int(dead.sum())}/{self.K}, largest share {float(nb.max() / n):.3f}")
        self.Wc = Wc
    @torch.no_grad()
    def encode(self, M, pool, keep):                     # -> read-out features [N, 4K] and (if keep) the pooled map [N, K, H', W'] half
        Q, out = [], []; Ho = M.size(2) - self.p + 1; Wo = M.size(3) - self.p + 1; w2 = (self.Wc ** 2).sum(1)
        for s in range(0, len(M), a.bs):
            Pb = patches(M[s:s + a.bs].to(dev).float(), self.p); B, L, D = Pb.shape
            x = self.prep(Pb.reshape(-1, D)); d = ((x ** 2).sum(1, keepdim=True) - 2 * x @ self.Wc.t() + w2).clamp_min(0).sqrt()
            z = F.relu(d.mean(1, keepdim=True) - d)
            if a.tpool:
                z = F.avg_pool2d(z.reshape(-1, 1, self.g, self.g), 3, 1, 1, count_include_pad=False).reshape(-1, self.K)
            z = z.reshape(B, Ho, Wo, self.K).permute(0, 3, 1, 2)
            Q.append(F.adaptive_avg_pool2d(z, 2).reshape(B, -1).half().cpu())
            if keep: out.append((F.avg_pool2d(z, pool) if pool > 1 else z).half().cpu())
        return torch.cat(Q), (torch.cat(out) if keep else None)

# ------------------------------------------------------------------ read-out
nv = int(0.8 * len(ytr)); rows = []
def readout(name, Ftr, Fte, dims_note=""):
    val, _ = G.ridge([Ftr[:nv]], ytr[:nv], [Ftr[nv:]], ytr[nv:], 10)
    acc, d = G.ridge([Ftr], ytr, [Fte], yte, 10)
    k = min(10000, len(ytr)); acc10 = G.ridge([Ftr[:k]], ytr[:k], [Fte], yte, 10)[0] if k < len(ytr) else acc
    rows.append(dict(model=a.tag, layer=name, dims=d, white=a.white, proto=a.proto, units=a.units, seed=a.seed, ridge_val_acc=round(val, 4), ridge_test_acc=round(acc, 4), test_at_10000=round(acc10, 4),
                     n_train=len(ytr), n_test=len(yte), input=a.input, mode=a.mode, tpool=a.tpool, minutes=round((time.time() - t0) / 60, 1)))
    log(f">>> {a.tag} {name}: ridge val {val:.4f} | test {acc:.4f} | test with 10,000 labels {acc10:.4f} ({d} features)")
    os.makedirs("results", exist_ok=True)                # saved after every layer, so a crash later keeps the finished layers
    with open(f"results/som_{a.tag}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

Rtr, Rte = [], []
pool4 = lambda M: torch.cat([F.adaptive_avg_pool2d(M[s_:s_ + 2000].float(), 4).reshape(len(M[s_:s_ + 2000]), -1) for s_ in range(0, len(M), 2000)])
F0tr, F0te = pool4(Mtr), pool4(Mte)
readout("L0 (input, 4 x 4 pooled)", F0tr, F0te); del F0tr, F0te
for li in range(a.layers):
    p, pool = CFG[a.input][li]
    if Mtr is None or Mtr.size(2) < p: log(f"map {Mtr.size(2)} x {Mtr.size(3)} too small for layer {li + 1}; stopping"); break
    lay = Layer(UNITS[li], p, first_pixels=(li == 0 and a.input == "pixels"))
    log(f"layer {li + 1}: {lay.K} units, patch {p} x {p} x {Mtr.size(1)} channels, map {Mtr.size(2)} -> {Mtr.size(2) - p + 1}")
    lay.fit(Mtr); keep = li + 1 < a.layers
    Ftr, Mtr = lay.encode(Mtr, pool, keep); Fte, Mte = lay.encode(Mte, pool, keep); Rtr.append(Ftr); Rte.append(Fte)
    if li == 0 and a.save_feats:
        os.makedirs(os.path.dirname(a.save_feats) or ".", exist_ok=True)
        np.save(a.save_feats + "_train.npy", Ftr.numpy()); np.save(a.save_feats + "_test.npy", Fte.numpy())
    readout(f"L{li + 1}", Ftr, Fte)
    if not keep: break
if len(Rtr) > 1: readout(f"L1-L{len(Rtr)} together", torch.cat(Rtr, 1).float(), torch.cat(Rte, 1).float())
log("done")

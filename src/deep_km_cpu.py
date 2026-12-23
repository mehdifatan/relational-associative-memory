"""Deep k-means on pixels, up to 4 layers, built so that depth has a fair chance. No labels except the ridge read-out.
usage: python deep_km_cpu.py TAG [--units 1600,800,800,800] [--groups 16] [--gsize 64] [--proto learn|patches] [--seed 0] [--data-dir D]

Layer 1: identical to som_net.py --input pixels --mode kmeans (6 x 6 patches, contrast normalisation, ZCA, triangle code), then 3 x 3 pooling -> 9 x 9 map.
Layers 2-4: 3 x 3 patches with border padding, so the map stays 9 x 9 (in som_net.py it shrank to 3 x 3). A 3 x 3 patch of 1,600 channels has 14,400 values,
  too many for a useful distance, so units are split into groups; each group sees only --gsize channels that respond alike (one random channel plus the
  channels most correlated with it, as in Coates & Ng 2011, "Selecting receptive fields in deep networks"). Per group: standardise, ZCA, k-means, triangle code.
--proto patches: control, every layer uses the random patches k-means starts from (same seed), no learning.
Read-out: 2 x 2 quadrant pooling + ridge; each layer alone and L1..Ln together. Images are passed through all layers on the fly (little host memory)."""
import os, sys, time, csv, argparse
import numpy as np, torch, torch.nn.functional as F
import gabor_items as G
from fastridge import multi_ridge
ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("--units", default="1600,800,800,800"); ap.add_argument("--groups", type=int, default=16)
ap.add_argument("--gsize", type=int, default=64); ap.add_argument("--proto", default="learn", choices=["learn", "patches"]); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--n-train", type=int, default=50000); ap.add_argument("--n-test", type=int, default=10000); ap.add_argument("--samples", type=int, default=200000)
ap.add_argument("--samples2", type=int, default=100000); ap.add_argument("--epochs", type=int, default=15); ap.add_argument("--bs", type=int, default=50); ap.add_argument("--data-dir", default="./data")
ap.add_argument("--ckpt", default="", help="prefix: save every finished layer and every 5,000 images of features, so an interrupted run continues")
a = ap.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed); dev = G.dev; t0 = time.time(); U = [int(u) for u in a.units.split(",")]
log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)
Xtr, ytr, Xte, yte = G.load_cifar10(a.data_dir); Xtr, ytr, Xte, yte = Xtr[:a.n_train], np.asarray(ytr[:a.n_train]), Xte[:a.n_test], np.asarray(yte[:a.n_test])
f = lambda X: (torch.tensor(X).permute(0, 3, 1, 2).float() / 255.0).half(); Xtr, Xte = f(Xtr), f(Xte)

def zca(S):
    e, V = torch.linalg.eigh(torch.cov(S.t()).double()); return (V @ torch.diag(1.0 / torch.sqrt(e.clamp_min(0) + 0.1)) @ V.t()).float()
def kmeans(S, K, note=""):
    n = len(S); W = S[torch.randperm(n, device=S.device)[:K]].clone()
    if a.proto == "patches": return W
    for e in range(a.epochs):
        sb = torch.zeros_like(W); nb = torch.zeros(K, device=W.device); w2 = (W ** 2).sum(1)
        for s in range(0, n, 8192):
            x = S[s:s + 8192]; b = (w2 - 2 * x @ W.t()).argmin(1); sb.index_add_(0, b, x); nb.index_add_(0, b, torch.ones_like(b, dtype=torch.float))
        dead = nb < 1; W = torch.where(dead[:, None], S[torch.randint(0, n, (K,), device=S.device)], sb / nb.clamp_min(1)[:, None])
    if note: log(f"   {note}: empty units in the last epoch {int(dead.sum())}/{K}")
    return W
def tri(x, W):
    sh = x.shape[:-1]; x = x.reshape(-1, x.size(-1)); d = torch.addmm((W ** 2).sum(1)[None], x, W.t(), alpha=-2)    # same as deep_km.py, in place (faster on CPU)
    d.add_((x ** 2).sum(1, keepdim=True)).clamp_(min=0).sqrt_(); return d.neg_().sub_(d.mean(1, keepdim=True)).clamp_(min=0).reshape(*sh, -1)

class L1:
    def norm(self, P): return (P - P.mean(1, keepdim=True)) / (P.var(1, keepdim=True) + 10.0 / 255 ** 2 * P.size(1)).sqrt()
    def fit(self):
        n = len(Xtr); per = a.samples // n + 1; S = []; idx = torch.randperm(n)[:min(n, a.samples)]
        for s in range(0, len(idx), 1000):
            P = F.unfold(Xtr[idx[s:s + 1000]].to(dev).float(), 6).transpose(1, 2); j = torch.randint(0, P.size(1), (len(P), per), device=dev)
            S.append(torch.gather(P, 1, j[:, :, None].expand(-1, -1, P.size(2))).reshape(-1, P.size(2)))
        S = self.norm(torch.cat(S)[:a.samples]); self.mu = S.mean(0); self.Z = zca(S - self.mu); self.W = kmeans((S - self.mu) @ self.Z, U[0], "layer 1")
    def __call__(self, x):                                  # -> (read-out features, 9 x 9 map)
        P = F.unfold(x, 6).transpose(1, 2); B = len(P); z = tri((self.norm(P.reshape(-1, P.size(2))) - self.mu) @ self.Z, self.W).reshape(B, 27, 27, -1).permute(0, 3, 1, 2)
        return F.adaptive_avg_pool2d(z, 2).reshape(B, -1), F.avg_pool2d(z, 3)

class LN:
    def __init__(self, li): self.li = li; self.g = a.groups; self.K = U[li] // a.groups
    def patch(self, M, ch):                                 # 3 x 3 patches of the chosen channels, map size kept
        return F.unfold(F.pad(M[:, ch], (1, 1, 1, 1), mode="replicate"), 3).transpose(1, 2)
    def fit(self, below):
        idx = torch.randperm(len(Xtr))[:8000]; pos = min(81, a.samples2 // len(idx) + 1); maps = None        # 8,000 images, several positions each: ~2 GB host memory
        for s in range(0, len(idx), a.bs):
            m = below(Xtr[idx[s:s + a.bs]].to(dev).float())[1].half().cpu()
            if maps is None: maps = torch.empty((len(idx),) + m.shape[1:], dtype=torch.half)
            maps[s:s + a.bs] = m
        C = maps.size(1); gs = min(a.gsize, C)
        V = maps[:, :, 1::3, 1::3].permute(0, 2, 3, 1).reshape(-1, C)[:60000].to(dev).float(); V = (V - V.mean(0)) / (V.std(0) + 1e-6)
        cor = ((V.t() @ V) / len(V)).abs(); del V; seeds = torch.randperm(C)[:self.g]; self.par = []
        for g, c in enumerate(seeds.tolist()):
            ch = cor[c].topk(gs).indices; S = []
            for s in range(0, len(maps), 2000):
                P = self.patch(maps[s:s + 2000][:, ch.cpu()].to(dev).float(), slice(None)); j = torch.randint(0, P.size(1), (len(P), pos), device=dev)
                S.append(torch.gather(P, 1, j[:, :, None].expand(-1, -1, P.size(2))).reshape(-1, P.size(2)))
            S = torch.cat(S); mu, sd = S.mean(0), S.std(0) + 1e-3; S = (S - mu) / sd; Z = zca(S); self.par.append((ch, mu, sd, Z, kmeans(S @ Z, self.K, f"layer {self.li + 1} group 1" if g == 0 else "")))
    def __call__(self, M):
        B, _, H, Wd = M.shape; out = []
        for ch, mu, sd, Z, W in self.par: out.append(tri(((self.patch(M, ch) - mu) / sd) @ Z, W))
        z = torch.cat(out, 2).permute(0, 2, 1).reshape(B, -1, H, Wd); return F.adaptive_avg_pool2d(z, 2).reshape(B, -1), z

layers = []; nv = int(0.8 * len(ytr)); n = len(ytr)
def run(x, every=False):                                     # all layers fitted so far -> top features and map, or the features of every layer
    qs = []; m = x
    for l in layers: q, m = l(m); qs.append(q)
    return qs if every else (qs[-1], m)
def save(obj, f): torch.save(obj, f + ".tmp"); os.replace(f + ".tmp", f)
if a.ckpt: os.makedirs(os.path.dirname(a.ckpt) or ".", exist_ok=True)
with torch.no_grad():
    for li in range(len(U)):                                  # fit all layers first, then ONE pass over the images
        l = L1() if li == 0 else LN(li); f_ = f"{a.ckpt}_layer{li + 1}.pt"
        if a.ckpt and os.path.exists(f_): c = torch.load(f_, weights_only=False); l.__dict__.update(c["layer"]); torch.set_rng_state(c["rng"]); how = "loaded"
        else:
            l.fit() if li == 0 else l.fit(run); how = a.proto
            if a.ckpt: save(dict(layer=l.__dict__, rng=torch.get_rng_state()), f_)
        layers.append(l); log(f"layer {li + 1} ready ({how})")
    def enc(X, name):
        out = None; CH = 5000
        for c0 in range(0, len(X), CH):
            f_ = f"{a.ckpt}_{name}_{c0}.pt"; c1 = min(len(X), c0 + CH)
            if a.ckpt and os.path.exists(f_): part = torch.load(f_); how = "loaded"
            else:
                part, how = [], "done"
                for s in range(c0, c1, a.bs): part.append([q.half() for q in run(X[s:min(c1, s + a.bs)].to(dev).float(), True)])
                part = [torch.cat(z) for z in zip(*part)]
                if a.ckpt: save(part, f_)
            if out is None: out = [torch.empty((len(X), q.size(1)), dtype=torch.half) for q in part]
            for o, q in zip(out, part): o[c0:c1] = q
            log(f"   {name} images {c1}/{len(X)} {how}")
        return out
    P, Q = enc(Xtr, "train"), enc(Xte, "test"); log("features ready")
sets = {}
for li in range(len(U)):
    sets[f"L{li + 1}"] = [li]
    if li: sets[f"L1-L{li + 1} together"] = list(range(li + 1))
tasks = {"val": (nv, n), "test": (n, "test")}
if n > 10000: tasks["test10k"] = (10000, "test")
r = multi_ridge(P, ytr, Q, yte, sets, tasks, log=log); rows = []
for name in sets:
    acc, d = r[(name, "test")]; val = r[(name, "val")][0]; a10 = r.get((name, "test10k"), (float("nan"),))[0]
    rows.append(dict(model=a.tag, units=a.units, proto=a.proto, seed=a.seed, layer=name, dims=d, ridge_test_acc=round(acc, 4), ridge_val_acc=round(val, 4), test_at_10000=round(a10, 4), minutes=round((time.time() - t0) / 60, 1)))
    print(f"   {a.tag} {name}: val {val:.4f} | test {acc:.4f} | test with 10,000 labels {a10:.4f} ({d} features)", flush=True)
os.makedirs("results", exist_ok=True)
with open(f"results/cpu_{a.tag}.csv", "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f">>> {a.tag}: " + ", ".join(f"{x['layer']} {100 * x['ridge_test_acc']:.1f}" for x in rows) + f"  [{(time.time() - t0) / 60:.0f} min]", flush=True)

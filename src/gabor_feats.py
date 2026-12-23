"""Features of the Gabor best model (shared 74.6 %, or regional ART: 16 regions 75.15 %), in the standard CIFAR-10 order, to join with BioPlasticNet.

usage: python gabor_feats.py OUTDIR [--seed 0] [--data-dir ./data]
Writes base_{train,test}.npy (Gabor maps pooled 6 x 6 + 3 coarse channels), code_{train,test}.npy (7 streams x module 1 + module 2,
pooled 2 x 2: 8,400 values), y_{train,test}.npy. Same model as best.py, variant "best".
"""
import os, sys, time, argparse, gc
import numpy as np, torch, torch.nn.functional as F
import gabor_items as G
from freqtest import coarse_maps
import best, regional

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--data-dir", default="./data")
ap.add_argument("--n-train", type=int, default=0, help="first n training images only (0: all)"); ap.add_argument("--n-test", type=int, default=0)
ap.add_argument("--model", default="shared", choices=["shared", "quadrants", "regions16"], help="shared: best.py model; regions16: regional ART (best so far)")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); torch.manual_seed(a.seed); t0 = time.time(); nf = 6
Xtr, ytr, Xte, yte = G.load_cifar10(a.data_dir)                          # standard order (same as torchvision)
if a.n_train: Xtr, ytr = Xtr[:a.n_train], ytr[:a.n_train]
if a.n_test: Xte, yte = Xte[:a.n_test], yte[:a.n_test]
f = lambda X: torch.tensor(X).permute(0, 3, 1, 2).float() / 255.0
Xtr, Xte = f(Xtr), f(Xte)
Mtr = G.gabor_maps(Xtr, 16, n_freqs=nf, fmin=0.04, fmax=0.45, dtype=torch.half); Mte = G.gabor_maps(Xte, 16, n_freqs=nf, fmin=0.04, fmax=0.45, dtype=torch.half)
pool6 = lambda M: torch.cat([F.adaptive_avg_pool2d(M[s:s + 5000].float(), 6).reshape(len(M[s:s + 5000]), -1) for s in range(0, len(M), 5000)])
np.save(f"{a.out}/base_train.npy", torch.cat([pool6(Mtr), coarse_maps(Xtr, 6).reshape(len(Xtr), -1)], 1).half().numpy())
np.save(f"{a.out}/base_test.npy", torch.cat([pool6(Mte), coarse_maps(Xte, 6).reshape(len(Xte), -1)], 1).half().numpy())
def coarse_stream(X):
    c = coarse_maps(X, 16)
    return torch.cat([c, F.avg_pool2d(c, 3, 1, 1, count_include_pad=False), F.avg_pool2d(c, 5, 1, 2, count_include_pad=False)], 1).half()
Ctr, Cte = coarse_stream(Xtr), coarse_stream(Xte); del Xtr, Xte; gc.collect()
streams = [(Mtr, Mte, torch.tensor([c * nf * 8 + fq * 8 + o for c in range(3) for o in range(8)])) for fq in range(nf)] + [(Ctr, Cte, torch.arange(Ctr.size(1)))]
ctr, cte = [], []
for si, (A, B, idx) in enumerate(streams):
    if a.model == "shared": (a1, a2), (b1, b2) = best.run_stream(A, B, idx, a.seed + 100 * (si + 1), 50, 100)
    else:
        nreg, mp, mr = regional.SETTINGS[a.model]; (a1, a2), (b1, b2) = regional.run_stream(A, B, idx, a.seed + 100 * (si + 1), nreg, mp, mr)
    ctr += [a1.reshape(len(a1), -1), a2.reshape(len(a2), -1)]; cte += [b1.reshape(len(b1), -1), b2.reshape(len(b2), -1)]
    print(f"stream {si + 1}/7 done ({time.time() - t0:.0f}s)", flush=True)
np.save(f"{a.out}/code_train.npy", torch.cat(ctr, 1).numpy()); np.save(f"{a.out}/code_test.npy", torch.cat(cte, 1).numpy())
np.save(f"{a.out}/y_train.npy", np.asarray(ytr)); np.save(f"{a.out}/y_test.npy", np.asarray(yte))
print(f"saved {a.out} ({time.time() - t0:.0f}s)")

"""Join: 16-region ART model (Gabor) + one layer of prototypes on pixels; ridge read-out (labels only there).
usage: python join_km.py SEED FEATDIR [--data-dir D] [--units 1600] [--n-train N --n-test N]
Makes the features it needs if they are not in FEATDIR (local disk, lost with the session). Writes results/join_sSEED.csv after every row."""
import os, sys, csv, time, argparse, subprocess
import numpy as np, torch
ap = argparse.ArgumentParser(); ap.add_argument("seed", type=int); ap.add_argument("dir"); ap.add_argument("--data-dir", default="./data"); ap.add_argument("--units", type=int, default=1600)
ap.add_argument("--n-train", type=int, default=50000); ap.add_argument("--n-test", type=int, default=10000)
a = ap.parse_args(); t0 = time.time(); os.makedirs(a.dir, exist_ok=True); os.makedirs("results", exist_ok=True)
N = f"--n-train {a.n_train} --n-test {a.n_test} --seed {a.seed} --data-dir {a.data_dir}"
def need(files, cmd):
    if not all(os.path.exists(f) for f in files): print("making features:", cmd, flush=True); subprocess.run(f"{sys.executable} -u {cmd}", shell=True, check=True)
reg = f"{a.dir}/regional_s{a.seed}"; pre = {k: f"{a.dir}/{k}_s{a.seed}" for k in ("learn", "patches")}
for k in pre: need([pre[k] + "_test.npy"], f"som_net.py tmp_{k}_s{a.seed} --input pixels --mode kmeans --layers 1 --units {a.units} --proto {k} --save-feats {pre[k]} {N}")
need([reg + "/y_test.npy"], f"gabor_feats.py {reg} --model regions16 {N}")
import gabor_items as G
L = lambda f: torch.from_numpy(np.load(f))
ytr, yte = np.load(reg + "/y_train.npy"), np.load(reg + "/y_test.npy"); nv = int(0.8 * len(ytr))
R = [(L(f"{reg}/{k}_train.npy"), L(f"{reg}/{k}_test.npy")) for k in ("base", "code")]
KM, RP = [(L(pre[k] + "_train.npy"), L(pre[k] + "_test.npy")) for k in ("learn", "patches")]
rows = []
for name, parts in (("regional (16-region ART)", R), ("k-means pixels", [KM]), ("random patches pixels", [RP]), ("regional + k-means", R + [KM]), ("regional + random patches", R + [RP])):
    val = G.ridge([p[0][:nv] for p in parts], ytr[:nv], [p[0][nv:] for p in parts], ytr[nv:], 10)[0]
    acc, d = G.ridge([p[0] for p in parts], ytr, [p[1] for p in parts], yte, 10)
    rows.append(dict(model=name, seed=a.seed, dims=d, ridge_test_acc=round(acc, 4), ridge_val_acc=round(val, 4)))
    print(f">>> seed {a.seed} {name}: val {val:.4f} | test {acc:.4f} ({d} features, {(time.time() - t0) / 60:.1f} min)", flush=True)
    with open(f"results/join_s{a.seed}.csv", "w", newline="") as f: w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

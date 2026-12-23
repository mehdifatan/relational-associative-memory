"""Which Gabor frequency set fits 32 x 32 images? Gabor maps alone + ridge (no learning, so no seeds needed: the result is deterministic).

sets:
  current        6 bands 0.04-0.45 cycles/px (lowest two truncated at 1.1-1.7 sigma, highest near the 0.5 limit)
  proper         6 bands 0.10-0.40 (0.4-octave spacing; every kernel holds >= 2.5 sigma; top band below the limit)
  proper_coarse  proper + 3 coarse channels: the colour-opponent channels (L, R-G, B-Y) themselves, average-pooled (low-pass)
  current_coarse current + the same 3 coarse channels
Each read out from maps pooled to 8 x 8 and to 6 x 6 (the stream model's read-out).

usage: python freqtest.py --sets current,proper [--n-train 50000]     (needs gabor_items.py in the same folder)
"""
import time, argparse, csv
import numpy as np, torch, torch.nn.functional as F
import gabor_items as G

dev = G.dev
SETS = {"current": (6, 0.04, 0.45), "proper": (6, 0.10, 0.40)}


@torch.no_grad()
def coarse_maps(X, grid, bs=500):
    out = []
    for s in range(0, len(X), bs):
        x = X[s:s + bs].to(dev); r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        opp = torch.cat([(r + g + b) / 3, r - g, b - (r + g) / 2], 1); out.append(F.adaptive_avg_pool2d(opp, grid).cpu())
    return torch.cat(out)


def check_bank(nf, fmin, fmax):
    R, I = G.gabor_bank(nf, 8, fmin, fmax); lines = []
    for k, (r, i) in enumerate(zip(R, I)):
        f = fmin * (fmax / fmin) ** (k / max(1, nf - 1)); sig = 0.56 / f; sz = r.shape[-1]
        H = np.abs(np.fft.fft2((r[0, 0] + 1j * i[0, 0]).numpy(), s=(256, 256))); fy, fx = np.unravel_index(H.argmax(), H.shape)
        fx = fx / 256 if fx < 128 else (fx - 256) / 256; fy = fy / 256 if fy < 128 else (fy - 256) / 256
        lines.append(f"{f:.3f}->{np.hypot(fx, fy):.3f} ({sz // 2 / sig:.1f}s)")
    return "  ".join(lines)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sets", default="current,proper,proper_coarse,current_coarse")
    ap.add_argument("--n-train", type=int, default=50000); ap.add_argument("--n-test", type=int, default=10000)
    ap.add_argument("--data-dir", default="./data"); ap.add_argument("--tag", default=""); a = ap.parse_args(); t0 = time.time()
    Xtr, ytr, Xte, yte, ncls = G.load_data("cifar10", a.data_dir, a.n_train, a.n_test, 0)
    rows = []
    for name in a.sets.split(","):
        base = name.replace("_coarse", ""); nf, fmin, fmax = SETS[base]
        print(f"{name}: bands nominal->measured (kernel half-width in sigma): {check_bank(nf, fmin, fmax)}", flush=True)
        for grid in (8, 6):
            Mtr = G.gabor_maps(Xtr, grid, n_freqs=nf, fmin=fmin, fmax=fmax); Mte = G.gabor_maps(Xte, grid, n_freqs=nf, fmin=fmin, fmax=fmax)
            ptr, pte = [Mtr], [Mte]
            if name.endswith("_coarse"): ptr.append(coarse_maps(Xtr, grid)); pte.append(coarse_maps(Xte, grid))
            t = time.time(); acc, d = G.ridge(ptr, ytr, pte, yte, ncls)
            rows.append(dict(set=name, grid=grid, test_acc=acc, dims=d))
            print(f"  {name:16s} grid {grid}x{grid}: {acc:.4f}   dims {d:6d}  ({time.time()-t:.0f}s)", flush=True)
            del Mtr, Mte, ptr, pte
    out = f"freqtest{a.tag}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"wrote {out}  (total {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()

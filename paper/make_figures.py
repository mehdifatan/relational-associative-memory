"""Figures 2-4 of the paper from ../results/*.csv.   usage: cd paper && python make_figures.py"""
import csv, os
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
INK, INK2, GRID, BLUE, GRAY = "#191919", "#666666", "#e7e7e7", "#257de0", "#8c8c8c"
plt.rcParams.update({"font.size": 8.5, "font.family": "DejaVu Sans", "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False, "ytick.major.size": 0, "xtick.major.size": 0, "pdf.fonttype": 42})
rd = lambda f: list(csv.DictReader(open(os.path.join("..", "results", f)))); num = lambda s: float(s) if s else 0.0
os.makedirs("figures", exist_ok=True)
def dots(ax, rows, lab, val, sd, note):
    for i, r in enumerate(rows):
        y = len(rows) - 1 - i; v, e = num(r[val]), num(r[sd]); ax.plot([v - e, v + e], [y, y], color=BLUE, lw=2, solid_capstyle="round"); ax.plot(v, y, "o", ms=7, color=BLUE, mec="white", mew=1.2)
        ax.text(1.02, y, note(r), va="center", fontsize=8, color=INK2, transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[lab] for r in rows][::-1]); ax.set_ylim(-0.6, len(rows) - 0.4); ax.grid(axis="x", color=GRID, lw=0.7); ax.set_axisbelow(True)
# Figure 2: gains over matched controls
R = rd("learning_vs_controls.csv"); S, L = [r for r in R if r["group"] == "structure"], [r for r in R if r["group"] == "learning"]
fig, axs = plt.subplots(2, 1, figsize=(6.6, 3.9), sharex=True, gridspec_kw={"height_ratios": [len(S), len(L)], "hspace": 0.32})
for ax, rows, t in ((axs[0], S, "Structure"), (axs[1], L, "Learning")):
    dots(ax, rows, "comparison", "gain_points", "sd", lambda r: f"{num(r['gain_points']):+.2f}  ({r['wins']})".replace("-", "\u2212")); ax.axvline(0, color=GRAY, lw=1); ax.set_title(t, loc="left", fontsize=9, fontweight="bold")
axs[1].set_xlabel("Gain in test accuracy over the control (points)"); fig.savefig("figures/gains.pdf", bbox_inches="tight"); plt.close(fig)
# Figure 3: drift
fig, ax = plt.subplots(figsize=(5.0, 2.0)); rows = rd("drift.csv"); dots(ax, rows, "memory", "drift_points", "sd", lambda r: f"{num(r['drift_points']):.1f}"); ax.axvline(0, color=GRAY, lw=1)
ax.set_xlabel("Accuracy lost by frozen read-outs (points; lower is better)"); fig.savefig("figures/drift.pdf", bbox_inches="tight"); plt.close(fig)
# Figure 4: width and depth
P = rd("pixel_prototypes.csv"); mean = lambda k, u: np.mean([100 * float(r["test_acc"]) for r in P if r["prototypes"] == k and int(r["units"]) == u]); sdv = lambda k, u: np.std([100 * float(r["test_acc"]) for r in P if r["prototypes"] == k and int(r["units"]) == u], ddof=1)
U = [400, 1600, 4096]; fig, ax = plt.subplots(figsize=(5.4, 3.0))
for k, c, m, n, dy in (("kmeans", BLUE, "o", "One layer, learned", 9), ("patches", GRAY, "s", "One layer, unlearned patches", -13)):
    x = [4 * u for u in U]; y = [mean(k, u) for u in U]; ax.errorbar(x, y, yerr=[sdv(k, u) for u in U], color=c, lw=2, marker=m, ms=7, mec="white", mew=1.2, label=n)
    for a, b, off in zip(x, y, ((0, dy) if k == "patches" else (-10, 7), (-17, 2) if k == "kmeans" else (15, -10), (16, 5) if k == "kmeans" else (16, -9))): ax.annotate(f"{b:.1f}", (a, b), xytext=off, textcoords="offset points", ha="center", fontsize=8)
for k, c in (("learned", BLUE), ("unlearned", GRAY)):      # colour = learned or not, line style = one layer or several
    D = [r for r in rd("depth.csv") if r["layers"] in ("L1", "L1-L2", "L1-L3", "L1-L4") and r["network"] == "deep" and r["prototypes"] == k]
    X, Y = [int(r["features"]) for r in D], [100 * float(r["test_acc"]) for r in D]
    ax.plot(X, Y, ls="--", lw=1.6, color=c, marker="D", ms=6, mfc="white", mec=c, mew=1.6, label=f"1 to 4 layers, {k} (one seed)")
    if k == "learned":                                         # the unlearned points sit at the same x positions
        for n, x, y in zip((2, 3, 4), X[1:], Y[1:]): ax.annotate(f"{n} layers", (x, y), xytext=(0, 9) if n < 4 else (-14, 9), textcoords="offset points", ha="center", fontsize=8)
ax.set_ylim(69, 81); ax.set_xlim(0, 18200); ax.set_xlabel("Read-out features"); ax.set_ylabel("Test accuracy (%)"); ax.grid(axis="y", color=GRID, lw=0.7); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=8, loc="lower right"); ax.xaxis.set_major_formatter(lambda v, _: f"{int(v):,}")
fig.savefig("figures/width_depth.pdf", bbox_inches="tight"); plt.close(fig); print("figures written")

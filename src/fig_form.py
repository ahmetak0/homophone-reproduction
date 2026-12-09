"""Figures for Part 3: mean time-normalized spectrograms of one homophone pair
(+ their difference) and a paper-vs-ours accuracy comparison."""
import json, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, MID = "#257de0", "#f47230", "#efefef"
SEQ = LinearSegmentedColormap.from_list("seq", ["#f5f9ff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", [BLUE, MID, ORANGE])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.edgecolor": GRID, "axes.titlesize": 12, "axes.titleweight": "bold"})

sel = pd.read_parquet("data/tokens_sel.parquet")
X = np.load("data/X_tnspec.npy")                       # (n, 21, 50)
pair = sys.argv[1] if len(sys.argv) > 1 else "right/write"
a, b = pair.split("/")
Ma, Mb = X[(sel.word == a).values].mean(0), X[(sel.word == b).values].mean(0)
vmin, vmax = min(Ma.min(), Mb.min()), max(Ma.max(), Mb.max())

fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), constrained_layout=True)
for k, (M, w) in enumerate([(Ma, a), (Mb, b)]):
    im = ax[k].imshow(M, origin="lower", aspect="auto", cmap=SEQ, vmin=vmin, vmax=vmax)
    ax[k].set_title(f"“{w}”  (n = {(sel.word == w).sum()})")
fig.colorbar(im, ax=ax[:2], label="dB", shrink=.9)
D = Ma - Mb; lim = np.abs(D).max()
im2 = ax[2].imshow(D, origin="lower", aspect="auto", cmap=DIV, norm=TwoSlopeNorm(0, -lim, lim))
ax[2].set_title(f"fark ({a} − {b})")
fig.colorbar(im2, ax=ax[2], label="dB", shrink=.9)
for x in ax:
    x.set_xlabel("normalize zaman adımı (1–50)"); x.set_ylabel("Mel bandı")
    x.set_xticks([0, 24, 49], ["1", "25", "50"]); x.set_yticks([0, 10, 20], ["1", "11", "21"])
fig.savefig(f"figs/fig1_tnspec_{a}_{b}.png", dpi=180)

# accuracy comparison
r = json.load(open("results/form_lda.json"))
ph = json.load(open("results/phone_lda.json"))
print(r, ph)

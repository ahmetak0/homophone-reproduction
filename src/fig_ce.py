"""Figure for Part 5 (paper Fig. 3 style): partial effects of the CE GAM on the
spectral logit, plus the te(p_prev, p_next) surface."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

INK, INK2, GRID, BLUE = "#191919", "#666666", "#e6e6e6", "#257de0"
DIV = LinearSegmentedColormap.from_list("div", ["#257de0", "#efefef", "#f47230"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.edgecolor": GRID, "axes.titlesize": 12, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False})
pe = pd.read_csv("results/ce_gam_partial.csv")
te = pd.read_csv("results/ce_gam_te.csv")
names = {"ce_logit": ("CE logiti (GPT-2)", "anlamsal ayırt edilebilirlik"),
         "logfreq": ("log kelime frekansı", "frekans"),
         "dur": ("kelime süresi (s)", "süre")}
fig, ax = plt.subplots(1, 4, figsize=(15, 3.4), constrained_layout=True)
for a, v in zip(ax[:3], ["ce_logit", "logfreq", "dur"]):
    q = pe[pe["var"] == v]
    a.fill_between(q.x, q.fit - 1.96 * q.se, q.fit + 1.96 * q.se, color=BLUE, alpha=.18, lw=0)
    a.plot(q.x, q.fit, color=BLUE, lw=2)
    a.axhline(0, color=GRID, lw=1, zorder=0)
    a.set_xlabel(names[v][0]); a.set_title(names[v][1])
ax[0].set_ylabel("spektral logit üzerindeki kısmi etki")
P = te.pivot(index="p_next", columns="p_prev", values="fit")
lim = np.abs(P.values).max()
im = ax[3].pcolormesh(P.columns, P.index, P.values, cmap=DIV, norm=TwoSlopeNorm(0, -lim, lim), shading="auto")
ax[3].contour(P.columns, P.index, P.values, colors=INK2, linewidths=.6, levels=6)
ax[3].set_xlabel("log P(prev | word)"); ax[3].set_ylabel("log P(next | word)")
ax[3].set_title("bağlam olasılıkları")
fig.colorbar(im, ax=ax[3], shrink=.9)
fig.savefig("figs/fig4_ce_gam.png", dpi=180)

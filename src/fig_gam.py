"""Figures for Part 4: (a) GAM-predicted phone-logit trajectories for the pair
with the largest and smallest Delta AIC (paper Fig. 2 style); (b) real vs
label-permuted Delta AIC distributions."""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.edgecolor": GRID, "axes.titlesize": 12, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False})

res = pd.read_csv("results/phone_gam_daic.csv")
pr = pd.read_csv("results/phone_gam_preds.csv")
pm = res.groupby("pair").dAIC.mean().sort_values()
picks = [pm.index[-1], pm.index[0]]

for p in picks:
    segs = res[res.pair == p].segment.tolist()
    fig, ax = plt.subplots(1, len(segs), figsize=(3.6 * len(segs), 3.2), sharey=True,
                           constrained_layout=True, squeeze=False)
    for k, s in enumerate(segs):
        a = ax[0, k]
        g = pr[(pr.pair == p) & (pr.segment == s)]
        for w, c in zip(sorted(g.word.unique()), [BLUE, ORANGE]):
            q = g[g.word == w]
            a.fill_between(q.time, q.fit - 1.96 * q.se, q.fit + 1.96 * q.se, color=c, alpha=.18, lw=0)
            a.plot(q.time, q.fit, color=c, lw=2, label=w)
        d = res[(res.pair == p) & (res.segment == s)].dAIC.iloc[0]
        a.set_title(f"/{s}/   ΔAIC = {d:.1f}")
        a.axhline(0, color=GRID, lw=1, zorder=0)
        a.set_xlabel("normalize zaman")
    ax[0, 0].set_ylabel("fonem logiti (GAM tahmini)")
    ax[0, 0].legend(frameon=False)
    fig.suptitle(f"{p}  — ortalama ΔAIC {pm[p]:.1f}", fontweight="bold")
    fig.savefig(f"figs/fig2_gam_{p.replace('/', '_')}.png", dpi=180)

if os.path.exists("results/phone_gam_daic_perm.csv"):
    perm = pd.read_csv("results/phone_gam_daic_perm.csv")
    nperm = perm.perm.max()
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.6), gridspec_kw={"width_ratios": [2.2, 1]}, constrained_layout=True)
    ax = axs[0]
    bins = np.linspace(min(res.dAIC.min(), perm.dAIC.min()), res.dAIC.max(), 45)
    ax.hist(perm.dAIC, bins=bins, color=GRAY, density=True, edgecolor="white", linewidth=1,
            label=f"karıştırılmış etiketler ({len(perm)} model, ort. {perm.dAIC.mean():.1f})")
    ax.hist(res.dAIC, bins=bins, color=BLUE, alpha=.85, density=True, edgecolor="white", linewidth=1,
            label=f"gerçek etiketler ({len(res)} model, ort. {res.dAIC.mean():.1f})")
    ax.set_xlabel("ΔAIC (temel model − kelimeye özel GAM)")
    ax.set_ylabel("yoğunluk"); ax.legend(frameon=False)
    ax.set_title("segment modelleri: gerçek ve null dağılım")
    ax = axs[1]
    nm = perm.groupby("perm").dAIC.mean()
    ax.plot(nm.values, np.zeros(len(nm)) + np.random.default_rng(0).uniform(-.15, .15, len(nm)), "o", color=GRAY,
            ms=6, label=f"{nperm} permütasyon turunun ortalaması")
    ax.axvline(res.dAIC.mean(), color=BLUE, lw=2.5, label=f"gerçek ortalama = {res.dAIC.mean():.1f}")
    ax.set_ylim(-1, 1); ax.set_yticks([]); ax.set_xlim(0, res.dAIC.mean() * 1.15)
    ax.set_xlabel("90 modelin ortalama ΔAIC'si"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title(f"global test: p = 1/{nperm + 1} (en küçük olası)")
    fig.savefig("figs/fig3_daic_null.png", dpi=180)
print(pm.round(1).to_string())

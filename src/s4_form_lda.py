"""Step 4 (paper Sec. 3.1 sanity check): form vectors = flattened 21x50
time-normalized spectrogram (1050-d) -> PCA(50) -> LDA, as ONE pipeline so PCA is
refitted inside every training fold (no test-fold information leaks). 10-fold CV predicts
(a) the homophone pair and (b) the orthographic word. Baseline: same CV on
randomly permuted labels. Extra: speaker-grouped CV (no speaker in both train
and test), which the paper does not report.
"""
import json
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.model_selection import StratifiedKFold, GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline

sel = pd.read_parquet("data/tokens_sel.parquet")
for _c in sel.columns:
    if sel[_c].dtype != object and str(sel[_c].dtype).startswith(("string", "large_string")) or "pyarrow" in str(sel[_c].dtype) or str(sel[_c].dtype) == "str":
        sel[_c] = sel[_c].astype(object)
X = np.load("data/X_tnspec.npy").reshape(len(sel), -1)          # 1050-d
var = PCA(n_components=50, random_state=0).fit(X).explained_variance_ratio_.sum()   # report only
print(f"PCA 1050 -> 50 keeps {var*100:.1f}% variance (paper: 90%)")
model = lambda: make_pipeline(PCA(n_components=50, random_state=0), LDA())
N_PERM = 20

rng = np.random.default_rng(0)
cv = StratifiedKFold(10, shuffle=True, random_state=0)
se = lambda a: a.std(ddof=1) / np.sqrt(len(a))
out = {"n_tokens": len(sel), "n_pairs": sel.pair.nunique(), "n_words": sel.word.nunique(),
       "pca_var": var}
for name, y in [("pair", sel.pair.values), ("word", sel.word.values)]:
    acc = cross_val_score(model(), X, y, cv=cv)
    perm = np.array([cross_val_score(model(), X, rng.permutation(y), cv=cv).mean() for _ in range(N_PERM)])
    gk = cross_val_score(model(), X, y, cv=GroupKFold(min(10, sel.spk.nunique())), groups=sel.spk.values)
    out[name] = dict(acc=acc.mean(), se=se(acc), perm=perm.mean(), perm_se=se(perm), perm_max=perm.max(),
                     n_perm=N_PERM,
                     spk_grouped=gk.mean(), spk_grouped_se=se(gk), chance=1 / len(set(y)))
    print(f"{name:5s} ({len(set(y))} classes): acc {acc.mean()*100:.2f}% (SE {se(acc)*100:.2f}) | "
          f"perm {perm.mean()*100:.2f}% ({N_PERM}x, max {perm.max()*100:.2f}%) | speaker-grouped {gk.mean()*100:.2f}%")
json.dump(out, open("results/form_lda.json", "w"), indent=2, default=float)

"""Step 7 (paper Sec. 2.1 + 3.3): contextualized embeddings (GPT-2, 768-d,
5-word window ending with the target word) and spectral / CE logits.

Per homophone pair two LDAs predict word identity:
   spectral LDA : whole time-normalized spectrogram (1050-d)
   CE LDA       : GPT-2 contextualized embedding (768-d)
Logits are the LDA linear scores, signed toward the token's true word and
computed out-of-fold (10-fold CV) so they reflect generalisation.
Because each pair has only a few hundred tokens for 1050/768 dimensions we use
LDA with Ledoit-Wolf shrinkage (solver='lsqr', shrinkage='auto').
"""
import json, os, sys
import numpy as np
import pandas as pd
import torch
from transformers import GPT2TokenizerFast, GPT2Model
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.model_selection import StratifiedKFold, cross_val_predict

GPT2_DIR = sys.argv[1] if len(sys.argv) > 1 else "data/gpt2"
sel = pd.read_parquet("data/tokens_sel.parquet")
for _c in sel.columns:
    if sel[_c].dtype != object and str(sel[_c].dtype).startswith(("string", "large_string")) or "pyarrow" in str(sel[_c].dtype) or str(sel[_c].dtype) == "str":
        sel[_c] = sel[_c].astype(object)
X = np.load("data/X_tnspec.npy").reshape(len(sel), -1)

# ---------- contextualized embeddings ----------
import time; T0 = time.time()
CE_CACHE = "data/ce_gpt2.npy"
if os.path.exists(CE_CACHE) and np.load(CE_CACHE, mmap_mode="r").shape[0] != len(sel):
    os.remove(CE_CACHE)                                   # stale cache from another selection
if not os.path.exists(CE_CACHE):
    tok = GPT2TokenizerFast.from_pretrained(GPT2_DIR)
    model = GPT2Model.from_pretrained(GPT2_DIR).eval()
    torch.set_num_threads(2)
    E = np.zeros((len(sel), 768), np.float32)
    with torch.no_grad():
        for i, r in enumerate(sel.itertuples()):
            prefix = r.ctx4.strip()
            text = (prefix + " " + r.word).strip()
            n_pre = len(tok(prefix)["input_ids"]) if prefix else 0
            ids = tok(text, return_tensors="pt")["input_ids"]
            h = model(ids).last_hidden_state[0]          # (ntok, 768)
            E[i] = h[n_pre:].mean(0).numpy()              # mean over target sub-tokens
            if i % 2000 == 0:
                print("CE", i, "/", len(sel), flush=True)
    np.save("data/ce_gpt2.npy", E)
E = np.load(CE_CACHE)
print(f"CE done {time.time()-T0:.0f}s", flush=True)

# ---------- covariates: frequency and context probabilities ----------
allt = pd.read_parquet("data/tokens_all.parquet", columns=["word", "prev", "next"])
freq = allt.word.value_counts()
big_prev = allt.groupby(["word", "prev"]).size()      # count(prev, word)
big_next = allt.groupby(["word", "next"]).size()      # count(word, next)
sel["logfreq"] = np.log(sel.word.map(freq).values)
# P(prev | target) and P(next | target), add-1 smoothed, log scale
V = allt.word.nunique()
sel["p_prev"] = [np.log((big_prev.get((w, p), 0) + 1) / (freq[w] + V)) for w, p in zip(sel.word, sel.prev)]
sel["p_next"] = [np.log((big_next.get((w, n), 0) + 1) / (freq[w] + V)) for w, n in zip(sel.word, sel["next"])]

# ---------- per-pair LDAs ----------
rng = np.random.default_rng(0)
rows, acc = [], []
for pair, g in sel.groupby("pair", sort=False):
    idx = g.index.values
    y = g.word.values
    cv = StratifiedKFold(10, shuffle=True, random_state=0)
    res = {}
    for name, M in [("spectral", X[idx]), ("ce", E[idx])]:
        lda = LDA(solver="lsqr", shrinkage="auto")
        d = cross_val_predict(lda, M, y, cv=cv, method="decision_function")
        classes = np.unique(y)                       # sklearn sorts classes
        signed = np.where(y == classes[1], d, -d)    # positive = toward true word
        res[name] = signed
        res[name + "_acc"] = (signed > 0).mean()
    # permutation baseline (spectral), accuracy against permuted labels
    yp = rng.permutation(y)
    dp = cross_val_predict(LDA(solver="lsqr", shrinkage="auto"), X[idx], yp, cv=cv)
    acc.append(dict(pair=pair, spectral_acc=res["spectral_acc"], ce_acc=res["ce_acc"],
                    perm_acc=(dp == yp).mean()))
    rows.append(g.assign(spectral_logit=res["spectral"], ce_logit=res["ce"]))
    print(f"[{time.time()-T0:.0f}s] ", end="")
    print(f"{pair:18s} spectral {res['spectral_acc']:.2f}  CE {res['ce_acc']:.2f}  perm {(dp == yp).mean():.2f}", flush=True)

acc = pd.DataFrame(acc); acc.to_csv("results/spectral_ce_acc.csv", index=False)
out = pd.concat(rows)
out[["tok_id", "pair", "word", "spk", "dur", "logfreq", "p_prev", "p_next", "pre_pause", "post_pause",
     "spectral_logit", "ce_logit"]].to_csv("data/spectral_ce_logits.csv", index=False)
se = lambda a: a.std(ddof=1) / np.sqrt(len(a))
summ = {k: dict(mean=acc[k].mean(), se=se(acc[k])) for k in ["spectral_acc", "ce_acc", "perm_acc"]}
json.dump(summ, open("results/spectral_ce.json", "w"), indent=2)
print({k: f"{v['mean']:.3f} (SE {v['se']:.3f})" for k, v in summ.items()})

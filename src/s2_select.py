"""Step 2: find heterographic homophone pairs (CMUdict) in the token table and
apply the paper's selection criteria:
  (1) each word type has >= MIN_TOK tokens; types above CAP are downsampled to CAP
      (paper: MIN_TOK = CAP = 200)
  (2) each token appears in a unique context (up to 10 preceding words)
Extra (needed because we have phone-level alignments): the token's aligned phone
sequence must equal the dictionary pronunciation shared by the pair.

usage: python s2_select.py MIN_TOK CAP
"""
import sys, re, itertools
from collections import defaultdict
import numpy as np
import pandas as pd
import cmudict

MIN_TOK = int(sys.argv[1]) if len(sys.argv) > 1 else 200
CAP = int(sys.argv[2]) if len(sys.argv) > 2 else 200
SEED = 1

# spelling variants / not real lexical homophone contrasts
EXCLUDE = {frozenset(p) for p in [
    ("gray", "grey"), ("ax", "axe"), ("okay", "ok"), ("mr", "mister"), ("doctor", "dr"),
    ("aye", "ay"), ("o", "oh"), ("ah", "a"), ("ere", "air"), ("ere", "e'er"),
    ("whoa", "woe"), ("mrs", "missus"), ("st", "street"),
    ("honor", "honour"), ("color", "colour"), ("favor", "favour"), ("labor", "labour"),  # spelling variants
]}

df = pd.read_parquet("data/tokens_all.parquet")
df = df[df.word.str.fullmatch(r"[a-z]+")]
counts = df.word.value_counts()
vocab = set(counts.index)

cmu = cmudict.dict()
strip = lambda pron: " ".join(re.sub(r"\d", "", p) for p in pron)
by_pron = defaultdict(set)
for w in vocab:
    for pron in cmu.get(w, [])[:1]:             # primary pronunciation only:
        by_pron[" ".join(pron)].add(w)          # avoids weak-form pairs (are/or -> ER)

cand = {}
for pron, ws in by_pron.items():
    ws = sorted(ws)
    for a, b in itertools.combinations(ws, 2):
        if frozenset((a, b)) in EXCLUDE:
            continue
        cand[(a, b)] = strip(pron.split())

# keep only tokens whose aligned phones match the shared pronunciation
rows = []
for (a, b), pr in cand.items():
    for w in (a, b):
        sub = df[(df.word == w) & (df.phones == pr)]
        sub = sub.drop_duplicates(subset=["word", "ctx10"])   # unique context
        rows.append((a, b, w, pr, len(sub)))
cnt = pd.DataFrame(rows, columns=["a", "b", "w", "pron", "n"])
pair_n = cnt.groupby(["a", "b", "pron"]).n.min().reset_index().sort_values("n", ascending=False)
pair_n.to_csv("results/candidate_pairs.csv", index=False)

# disjoint pairs, greedy by min count
used, chosen = set(), []
for _, r in pair_n.iterrows():
    if r.n < MIN_TOK:
        break
    if r.a in used or r.b in used:
        continue
    used |= {r.a, r.b}
    chosen.append(r)
chosen = pd.DataFrame(chosen)
print(f"pairs with >= {MIN_TOK} tokens per word: {len(chosen)}")
print(chosen.to_string(index=False))

rng = np.random.default_rng(SEED)
sel = []
for _, r in chosen.iterrows():
    for w in (r.a, r.b):
        sub = df[(df.word == w) & (df.phones == r.pron)].drop_duplicates(subset=["word", "ctx10"])
        if len(sub) > CAP:
            sub = sub.iloc[rng.choice(len(sub), CAP, replace=False)]
        sub = sub.assign(pair=f"{r.a}/{r.b}", pron=r.pron)
        sel.append(sub)
sel = pd.concat(sel).reset_index(drop=True)
sel["tok_id"] = np.arange(len(sel))
sel.to_parquet("data/tokens_sel.parquet")
print("selected tokens:", len(sel), "pairs:", sel.pair.nunique(), "types:", sel.word.nunique(),
      f"mean dur {sel.dur.mean()*1000:.0f} ms (SD {sel.dur.std()*1000:.0f})")

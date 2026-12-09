"""Step 5 (paper Sec. 3.2): phone logits.
For every homophone pair a multi-class LDA recognises only the phones of that
pair. Input = 3 consecutive time steps of the 21-band time-normalized Mel
spectrogram (63-d); target = MFA phone label of the centre step.
50 time steps -> 48 input/target pairs per token.
Phone logits = LDA linear scores (decision_function, before softmax).
Accuracy: 10-fold CV grouped by token; baseline: permuted labels.
"""
import json
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.model_selection import GroupKFold, cross_val_score

sel = pd.read_parquet("data/tokens_sel.parquet")
for _c in sel.columns:
    if sel[_c].dtype != object and str(sel[_c].dtype).startswith(("string", "large_string")) or "pyarrow" in str(sel[_c].dtype) or str(sel[_c].dtype) == "str":
        sel[_c] = sel[_c].astype(object)
X = np.load("data/X_tnspec.npy")           # (n, 21, 50)
LAB = np.load("data/phone_labels.npy")     # (n, 50)
rng = np.random.default_rng(0)
T = X.shape[2]
centres = np.arange(1, T - 1)              # 48 centre frames

long_rows, acc_rows = [], []
for pair, g in sel.groupby("pair", sort=False):
    ids = g.tok_id.values
    phones = list(dict.fromkeys(g.pron.iloc[0].split()))   # ordered unique phones
    F = np.stack([np.concatenate([X[ids, :, c - 1], X[ids, :, c], X[ids, :, c + 1]], axis=1)
                  for c in centres], axis=1)                # (ntok, 48, 63)
    Y = LAB[ids][:, centres]                                # (ntok, 48)
    Fm, Ym = F.reshape(-1, F.shape[-1]), Y.reshape(-1)
    grp = np.repeat(ids, len(centres))
    if len(set(Ym)) < 2:
        continue
    acc = cross_val_score(LDA(), Fm, Ym, cv=GroupKFold(10), groups=grp).mean()
    perm = cross_val_score(LDA(), Fm, rng.permutation(Ym), cv=GroupKFold(10), groups=grp).mean()
    acc_rows.append(dict(pair=pair, phones=" ".join(phones), acc=acc, perm=perm))

    clf = LDA().fit(Fm, Ym)
    D = clf.decision_function(Fm)
    if D.ndim == 1:                         # two-phone pair: binary LDA
        D = np.stack([-D, D], axis=1)
    D = D.reshape(len(ids), len(centres), -1)
    for ci, ph in enumerate(clf.classes_):
        for ti, c in enumerate(centres):
            long_rows.append(pd.DataFrame(dict(
                pair=pair, segment=ph, tok_id=ids, word=g.word.values,
                time=c / (T - 1), logit=D[:, ti, ci], dur=g.dur.values, spk=g.spk.values,
                pw=g.prev.values, nw=g["next"].values,
                pre_pause=g.pre_pause.values, post_pause=g.post_pause.values)))
    print(f"{pair:18s} phones={' '.join(phones):12s} acc={acc*100:5.1f}% perm={perm*100:5.1f}%", flush=True)

acc_df = pd.DataFrame(acc_rows)
acc_df.to_csv("results/phone_lda_acc.csv", index=False)
pd.concat(long_rows).to_csv("data/phone_logits_long.csv", index=False)
se = lambda a: a.std(ddof=1) / np.sqrt(len(a))
summ = dict(acc=acc_df.acc.mean(), acc_se=se(acc_df.acc), perm=acc_df.perm.mean(), perm_se=se(acc_df.perm))
json.dump(summ, open("results/phone_lda.json", "w"), indent=2)
print(f"MEAN phone-LDA acc {summ['acc']*100:.2f}% (SE {summ['acc_se']*100:.2f}) | perm {summ['perm']*100:.2f}%")

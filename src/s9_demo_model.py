"""Step 9: fit the final models used by the demo on ALL selected tokens and save
them, together with a small set of example clips (held out of the demo model so
the demo shows honest predictions on unseen recordings)."""
import json
import numpy as np, pandas as pd, joblib
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.pipeline import make_pipeline

sel = pd.read_parquet("data/tokens_sel.parquet")
X = np.load("data/X_tnspec.npy").reshape(len(sel), -1)
clips = np.load("data/demo_clips.npz")
rng = np.random.default_rng(0)

# hold out up to 4 clips per word for the demo gallery
clip_ids = np.array(sorted(int(k) for k in clips.files))
hold = []
for w, g in sel.loc[clip_ids].groupby("word"):
    hold += list(rng.choice(g.index.values, size=min(4, len(g)), replace=False))
hold = np.array(sorted(hold))
train = np.setdiff1d(np.arange(len(sel)), hold)

word_model = make_pipeline(PCA(50, random_state=0), LDA()).fit(X[train], sel.word.values[train])
pair_model = make_pipeline(PCA(50, random_state=0), LDA()).fit(X[train], sel.pair.values[train])
joblib.dump({"word": word_model, "pair": pair_model,
             "pair_of_word": dict(zip(sel.word, sel.pair))}, "demo/models.joblib", compress=3)

g = sel.loc[hold, ["word", "pair", "spk", "dur", "prev", "next"]].copy()
g["clip"] = [str(k) for k in hold]
np.savez_compressed("demo/gallery.npz", **{str(k): clips[str(k)] for k in hold})
g.reset_index(names="tok_id").to_csv("demo/gallery.csv", index=False)

acc_w = (word_model.predict(X[hold]) == sel.word.values[hold]).mean()
acc_p = (pair_model.predict(X[hold]) == sel.pair.values[hold]).mean()
json.dump({"n_train": int(len(train)), "n_gallery": int(len(hold)), "gallery_word_acc": acc_w,
           "gallery_pair_acc": acc_p}, open("demo/demo_model.json", "w"), indent=2)
print(f"gallery: {len(hold)} clips | word acc {acc_w:.1%} | pair acc {acc_p:.1%}")

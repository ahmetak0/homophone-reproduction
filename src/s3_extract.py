"""Step 3: cut every selected word token out of its utterance audio, compute the
time-normalized Mel spectrogram (21 x 50) and the phone label of each of the 50
time steps (from the MFA phone alignment).

usage: python s3_extract.py data/raw/*.parquet
"""
import sys, io, os
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
sys.path.insert(0, os.path.dirname(__file__))
from tnspec import time_normalized_mel, SR, WIN, T_STEPS

DEMO_CLIPS = 25   # audio clips per word kept for the demo

sel = pd.read_parquet("data/tokens_sel.parquet")
need = set(sel.utt)
by_utt = sel.groupby("utt")

X = np.zeros((len(sel), 21, T_STEPS), np.float32)
HOP = np.zeros(len(sel), np.int32)
LAB = np.empty((len(sel), T_STEPS), dtype=object)
done = np.zeros(len(sel), bool)
clips = {}
demo_quota = {w: DEMO_CLIPS for w in sel.word.unique()}

for path in sys.argv[1:]:
    pf = pq.ParquetFile(path)
    for rg in range(pf.num_row_groups):
        tb = pf.read_row_group(rg, columns=["id", "audio"])
        ids = tb.column("id").to_pylist()
        hit = [i for i, u in enumerate(ids) if u in need]
        if not hit:
            continue
        audio = tb.column("audio")
        for i in hit:
            a = audio[i].as_py()
            y, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32")
            assert sr == SR, sr
            for _, r in by_utt.get_group(ids[i]).iterrows():
                s0, s1 = int(round(r.start * SR)), int(round(r.end * SR))
                seg = y[s0:s1]
                S, hop = time_normalized_mel(seg, return_hop=True)
                k = r.tok_id
                X[k], HOP[k] = S, hop
                # phone label for each time step (frame centre)
                pts = [tuple(map(float, p.split(","))) for p in r.phone_times.split(";")]
                phs = r.phones.split()
                labs = []
                for f in range(T_STEPS):
                    tc = r.start + (f * hop + WIN / 2) / SR
                    j = next((j for j, (b, e) in enumerate(pts) if b <= tc < e), None)
                    if j is None:   # outside alignment edges -> nearest phone
                        j = int(np.argmin([min(abs(tc - b), abs(tc - e)) for b, e in pts]))
                    labs.append(phs[j])
                LAB[k] = labs
                done[k] = True
                if demo_quota[r.word] > 0:
                    clips[k] = (seg * 32767).astype(np.int16)
                    demo_quota[r.word] -= 1
    print("audio from", path, "done tokens:", done.sum(), "/", len(sel), flush=True)

assert done.all(), f"missing {np.sum(~done)} tokens"
np.save("data/X_tnspec.npy", X)
np.save("data/hop.npy", HOP)
np.save("data/phone_labels.npy", LAB.astype(str))
np.savez_compressed("data/demo_clips.npz", **{str(k): v for k, v in clips.items()})
print(f"mean hop {HOP.mean()/SR*1000:.2f} ms (SD {HOP.std()/SR*1000:.2f})")

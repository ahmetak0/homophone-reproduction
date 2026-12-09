"""Step 1: scan LibriSpeech-alignment parquet files (no audio) and build a
word-token table with timing, context and pause information.

usage: python s1_scan.py data/raw/*.parquet
"""
import sys, re
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

PAUSE_GAP = 0.05   # s; a gap >= 50 ms (or an empty/sil word) counts as a pause
SIL = {"", "sil", "sp", "spn", "<eps>", "<sil>"}

rows = []
utt_meta = []
for path in sys.argv[1:]:
    pf = pq.ParquetFile(path)
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=["id", "sex", "transcript", "words", "phonemes"]).to_pylist()
        for u in t:
            uid = u["id"]
            spk = uid.split("-")[0]
            words = [w for w in u["words"]]
            phones = u["phonemes"]
            # real words only, but remember silences for pause flags
            real = [(i, w) for i, w in enumerate(words) if (w["word"] or "").lower() not in SIL]
            for k, (i, w) in enumerate(real):
                prev_w = real[k - 1][1] if k > 0 else None
                next_w = real[k + 1][1] if k + 1 < len(real) else None
                pre_pause = int(prev_w is None or (w["start"] - prev_w["end"]) >= PAUSE_GAP)
                post_pause = int(next_w is None or (next_w["start"] - w["end"]) >= PAUSE_GAP)
                ph = [(p["phoneme"], p["start"], p["end"]) for p in phones
                      if p["start"] >= w["start"] - 1e-4 and p["end"] <= w["end"] + 1e-4
                      and (p["phoneme"] or "").lower() not in SIL]
                prev10 = " ".join(x[1]["word"].lower() for x in real[max(0, k - 10):k])
                prev4 = " ".join(x[1]["word"].lower() for x in real[max(0, k - 4):k])
                rows.append(dict(
                    utt=uid, file=path.split("/")[-1], spk=spk, sex=u["sex"],
                    widx=k, word=w["word"].lower(), start=w["start"], end=w["end"],
                    dur=w["end"] - w["start"],
                    prev=(prev_w["word"].lower() if prev_w else "<s>"),
                    next=(next_w["word"].lower() if next_w else "</s>"),
                    pre_pause=pre_pause, post_pause=post_pause,
                    phones=" ".join(re.sub(r"\d", "", p[0]) for p in ph),
                    phone_times=";".join(f"{p[1]:.3f},{p[2]:.3f}" for p in ph),
                    ctx10=prev10, ctx4=prev4))
    print("scanned", path, len(rows), flush=True)

df = pd.DataFrame(rows)
df.to_parquet("data/tokens_all.parquet")
print("total word tokens:", len(df), "utterances:", df.utt.nunique(), "speakers:", df.spk.nunique())

"""Homophone demo — Tseng & Baayen (Interspeech 2026) reproduction.

Run:  streamlit run demo/app.py
"""
import io, json, os, sys
import numpy as np, pandas as pd, joblib, librosa, soundfile as sf
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
from tnspec import time_normalized_mel, SR  # noqa: E402

SEQ = LinearSegmentedColormap.from_list("seq", ["#f5f9ff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96", "#0e3d7e"])
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#c8c8c8"

st.set_page_config(page_title="Sesteş kelimeler — spektrogram demosu", layout="wide")


@st.cache_resource
def load():
    m = joblib.load(os.path.join(HERE, "models.joblib"))
    gal = pd.read_csv(os.path.join(HERE, "gallery.csv"))
    clips = np.load(os.path.join(HERE, "gallery.npz"))
    return m, gal, clips


models, gal, clips = load()
word_m, pair_m, pair_of = models["word"], models["pair"], models["pair_of_word"]

st.title("Sesteş kelimeler gerçekten aynı mı duyuluyor?")
st.caption("Tseng & Baayen, *Time-normalized spectrograms reveal segmental differences in English "
           "heterographic homophones* (Interspeech 2026) — LibriSpeech üzerinde yeniden üretim · Ahmet Ak")

tab_demo, tab_res = st.tabs(["🔊 Canlı demo", "📊 Makale ile karşılaştırma"])

with tab_demo:
    left, right = st.columns([1, 2], gap="large")
    with left:
        src = st.radio("Ses kaynağı", ["Eğitimde kullanılmamış LibriSpeech klibi", "WAV yükle (tek kelime)"])
        y, true_word = None, None
        if src.startswith("Eğitimde"):
            pairs = sorted(gal.pair.unique())
            p = st.selectbox("Sesteş çift", pairs, index=pairs.index("right/write") if "right/write" in pairs else 0)
            sub = gal[gal.pair == p].reset_index(drop=True)
            labels = [f"{r.word}  ·  “…{r.prev} [{r.word}] {r.next}…”  ·  {r.dur*1000:.0f} ms" for r in sub.itertuples()]
            k = st.selectbox("Klip (eğitimde kullanılmadı)", range(len(sub)), format_func=lambda i: labels[i])
            row = sub.iloc[k]
            y = clips[str(row["clip"])].astype(np.float32) / 32767
            true_word = row.word
        else:
            f = st.file_uploader("Tek kelimelik WAV/FLAC", type=["wav", "flac", "ogg"])
            if f is not None:
                y, sr = sf.read(io.BytesIO(f.read()), dtype="float32", always_2d=True)
                y = librosa.resample(y.mean(1), orig_sr=sr, target_sr=SR) if sr != SR else y.mean(1)
                y, _ = librosa.effects.trim(y, top_db=30)
                st.caption("Sessizlik kırpıldı, 16 kHz'e örneklendi. En iyi sonuç listedeki kelimelerle alınır.")
        if y is not None:
            buf = io.BytesIO(); sf.write(buf, y, SR, format="WAV"); st.audio(buf.getvalue(), format="audio/wav")

    with right:
        if y is None:
            st.info("Bir klip seçin ya da kayıt yükleyin.")
        else:
            S = time_normalized_mel(y)                      # (21, 50)
            x = S.reshape(1, -1)
            pw = pd.Series(word_m.predict_proba(x)[0], index=word_m.classes_).sort_values(ascending=False)
            pp = pd.Series(pair_m.predict_proba(x)[0], index=pair_m.classes_).sort_values(ascending=False)
            pair_hat = pp.index[0]
            a, b = pair_hat.split("/")
            within = pw[[a, b]] / pw[[a, b]].sum()

            c1, c2, c3 = st.columns(3)
            c1.metric("Tahmin edilen çift", pair_hat, f"%{pp.iloc[0]*100:.0f} güven", delta_color="off")
            c2.metric("Tahmin edilen yazım", within.idxmax(), f"çift içinde %{within.max()*100:.0f}", delta_color="off")
            if true_word is not None:
                ok = within.idxmax() == true_word and pair_of[true_word] == pair_hat
                c3.metric("Gerçek kelime", true_word, "doğru ✓" if ok else "yanlış ✗",
                          delta_color="normal" if ok else "inverse")

            fig, ax = plt.subplots(1, 2, figsize=(11, 3.2), gridspec_kw={"width_ratios": [1.3, 1]},
                                   constrained_layout=True)
            ax[0].imshow(S, origin="lower", aspect="auto", cmap=SEQ)
            ax[0].set_title("Zaman-normalize Mel spektrogram (21 × 50)", fontsize=11)
            ax[0].set_xlabel("normalize zaman adımı"); ax[0].set_ylabel("Mel bandı")
            top = pw.head(8)[::-1]
            cols = [BLUE if w in (a, b) else GRAY for w in top.index]
            ax[1].barh(top.index, top.values, color=cols, height=.6)
            ax[1].set_title("En olası 8 kelime (62 sınıflı LDA)", fontsize=11)
            ax[1].set_xlim(0, 1); ax[1].spines[["top", "right"]].set_visible(False)
            for i, v in enumerate(top.values):
                ax[1].text(v + .01, i, f"%{v*100:.0f}", va="center", fontsize=9, color="#666666")
            st.pyplot(fig)
            st.caption("Mavi çubuklar = tahmin edilen çiftin iki yazımı. Çift, sesin genel şeklinden bulunur; "
                       "yazım seçimi ise makalenin gösterdiği ince akustik farklara dayanır.")

with tab_res:
    R = os.path.join(ROOT, "results")
    rows = []
    try:
        f = json.load(open(os.path.join(R, "form_lda.json")))
        ph = json.load(open(os.path.join(R, "phone_lda.json")))
        rows += [["Çift LDA doğruluğu", "79.30%", f"{f['pair']['acc']:.2%}", "2.82%", f"{f['pair']['perm']:.2%}"],
                 ["Kelime LDA doğruluğu", "51.13%", f"{f['word']['acc']:.2%}", "1.43%", f"{f['word']['perm']:.2%}"],
                 ["Fonem LDA doğruluğu", "81.53%", f"{ph['acc']:.2%}", "39.01%", f"{ph['perm']:.2%}"]]
        d = pd.read_csv(os.path.join(R, "phone_gam_daic.csv"))
        pn = os.path.join(R, "phone_gam_daic_perm.csv")
        null_txt = f"{pd.read_csv(pn).dAIC.mean():.2f}" if os.path.exists(pn) else "—"
        rows += [["Ortalama ΔAIC (segment GAM'leri, ML)", "54.28", f"{d.dAIC.mean():.2f}", "—", null_txt]]
        sc = json.load(open(os.path.join(R, "spectral_ce.json")))
        rows += [["Spektral logit doğruluğu", "0.75", f"{sc['spectral_acc']['mean']:.2f}", "0.65", f"{sc['perm_acc']['mean']:.2f}"],
                 ["GPT-2 CE logit doğruluğu", "0.99", f"{sc['ce_acc']['mean']:.2f}", "—", "—"]]
    except FileNotFoundError:
        pass
    st.dataframe(pd.DataFrame(rows, columns=["Ölçüm", "Makale", "Bizim", "Makale perm.", "Bizim perm."]),
                 hide_index=True, width="stretch")
    F = os.path.join(ROOT, "figs")
    for name in sorted(os.listdir(F)) if os.path.isdir(F) else []:
        if name.endswith(".png"):
            st.image(os.path.join(F, name), caption=name)

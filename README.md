# Sesteş Kelimelerde Segmental Farklar — Yeniden Üretim

**Ahmet Ak** · 24434981245 · Bursa Teknik Üniversitesi, Elektrik-Elektronik Mühendisliği Yüksek Lisans Programı
EEM5006 Sayısal Ses İşleme — Dönem Projesi

Tseng & Baayen, *"Time-normalized spectrograms reveal segmental differences in English heterographic
homophones"*, Proc. Interspeech 2026, s. 538–543, doi: [10.21437/Interspeech.2026-793](https://doi.org/10.21437/Interspeech.2026-793)
çalışmasının yöntemi, farklı bir veri setine (LibriSpeech) baştan uygulanmıştır.

[![Colab'da aç](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ahmetak0/homophone-reproduction/blob/main/notebooks/Homophone_Reproduction_Colab.ipynb)

## İçerik

| Klasör / dosya | Açıklama |
|---|---|
| `rapor/Rapor_IEEE_AhmetAk.pdf` | IEEE bildiri formatında proje raporu (LaTeX kaynağı: `rapor/rapor.tex`) |
| `sunum/Sunum_AhmetAk.pptx` | Sunum (14 slayt, konuşmacı notlu) |
| `notebooks/Homophone_Reproduction_Colab.ipynb` | Colab defteri: sonuçları yeniden üretir, demo içerir (~2 dk, GPU gerekmez) |
| `demo/app.py` | Streamlit demosu (`streamlit run demo/app.py`) |
| `src/` | Analiz hattı: s1–s9 (Python), s6/s6b/s6c/s8 (R, mgcv) |
| `data/` | Zaman-normalize spektrogramlar, fonem etiketleri, örnek tablosu |
| `results/` | Tüm sayısal sonuçlar (json/csv/log) |
| `figs/` | Rapor ve sunumdaki figürler |

## Sonuçlar (makale → bu çalışma)

| Ölçüm | Makale | Bu çalışma |
|---|---|---|
| Çift doğruluğu (31 sınıf) | %79,30 (perm. %2,82) | %80,61 (perm. %4,74) |
| Kelime doğruluğu (62 sınıf) | %51,13 (perm. %1,43) | %58,87 (perm. %2,32) |
| Konuşmacıya göre gruplu CV (çift / kelime) | — | %80,04 / %57,49 |
| Fonem doğruluğu | %81,53 (perm. %39,01) | %86,39 (perm. %41,62) |
| Ortalama ΔAIC, 90 segment GAM'i (ML) | 54,28 | 104,35 |
| Permütasyon null'ü (20 tur) | — | 26,30 ± 4,73 → global p = 1/21 |
| FDR ile anlamlı segment / ΔAIC > 0 olan | — | 47/90 / 85/90 |
| Spektral logit doğruluğu | 0,75 (perm. 0,65) | 0,71 (perm. 0,59) |
| GPT-2 CE logit doğruluğu | 0,99 | 0,998 |
| CE logiti → spektral logit | artan | artan |
| Frekans etkisi | U şeklinde | ters U |

## Çalıştırma

**Colab (önerilen):** Yukarıdaki rozete tıklayın, `Çalışma zamanı › Tümünü çalıştır`.

**Yerel:**
```bash
pip install -r requirements.txt
jupyter notebook notebooks/Homophone_Reproduction_Colab.ipynb   # sonuçların yeniden üretimi
streamlit run demo/app.py                                       # demo
```

**Tüm hattı sıfırdan çalıştırmak** için LibriSpeech hizalama verisi
([gilkeyio/librispeech-alignments](https://huggingface.co/datasets/gilkeyio/librispeech-alignments):
dev_clean, test_clean, train_clean_100 00–05) `data/raw/` klasörüne, GPT-2 small
(`openai-community/gpt2`: `config.json`, `model.safetensors`) `data/gpt2/` klasörüne konulup
`bash run_all.sh` çalıştırılır (R ve `mgcv` gerekir; 2 çekirdekte ~5 saat).

## Yöntem notları

- PCA ve LDA tek bir işlem hattındadır; PCA her çapraz doğrulama katında yeniden eğitilir.
- GAM karşılaştırmaları ML ile yapılmıştır (iki model sabit etkilerde farklıdır). 1.800 permütasyon modeli hız için
  fREML ile kurulmuştur; gerçek modellerde ML ile uyum r = 0,9999.
- Tek fonemli *eye/i* çifti fonem analizine girmez (30 çift, 90 segment modeli).
- Bu bir **kavramsal yeniden üretimdir**: makalenin verisi (Red Hen 2016) değil, LibriSpeech kullanılmıştır.

#!/bin/bash
# Full pipeline. Expects data/raw/*.parquet and data/gpt2/{config.json,model.safetensors}.
set -e
cd "$(dirname "$0")"
mkdir -p results figs demo
[ -f data/gpt2/tokenizer.json ] || python3 src/tiktoken2hf.py data/gpt2   # needs gpt2.tiktoken in data/gpt2
python3 src/s1_scan.py data/raw/*.parquet
python3 src/s2_select.py 30 200
python3 src/s3_extract.py data/raw/*.parquet
python3 src/s4_form_lda.py
python3 src/s5_phone_logits.py
Rscript src/s6_phone_gam.R ML     | tee results/s6.log      # real labels, maximum likelihood
Rscript src/s6_phone_gam.R fREML  | tee results/s6_fREML.log # same models, fast fit (agreement check)
Rscript src/s6b_gam_perm.R 20     | tee results/s6b.log     # 20 label permutations per segment model
Rscript src/s6c_compare.R         | tee results/s6c.log     # ML vs fREML; global + per-segment tests
python3 src/s7_spectral_ce.py data/gpt2 | tee results/s7.log
Rscript src/s8_ce_gam.R
python3 src/s9_demo_model.py
python3 src/fig_form.py right/write
python3 src/fig_gam.py
python3 src/fig_ce.py
echo "done — streamlit run demo/app.py"

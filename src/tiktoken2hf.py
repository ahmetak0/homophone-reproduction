"""Rebuild HF vocab.json + merges.txt for GPT-2 from whisper's gpt2.tiktoken (BPE ranks)."""
import base64, json, sys, os
d = sys.argv[1]
ranks = {}
for line in open(os.path.join(d, 'gpt2.tiktoken'), 'rb'):
    if line.strip():
        t, r = line.split()
        ranks[base64.b64decode(t)] = int(r)

def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~")+1)) + list(range(ord("¡"), ord("¬")+1)) + list(range(ord("®"), ord("ÿ")+1))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256+n); n += 1
    return dict(zip(bs, map(chr, cs)))
b2u = bytes_to_unicode()
tok = lambda b: ''.join(b2u[x] for x in b)

def bpe(token, max_rank):
    parts = [bytes([b]) for b in token]
    while True:
        best = None
        for i in range(len(parts)-1):
            r = ranks.get(parts[i]+parts[i+1])
            if r is not None and r < max_rank and (best is None or r < best[1]):
                best = (i, r)
        if best is None: break
        i = best[0]; parts = parts[:i] + [parts[i]+parts[i+1]] + parts[i+2:]
    return parts

merges = []
for t, r in sorted(ranks.items(), key=lambda x: x[1]):
    if len(t) == 1: continue
    p = bpe(t, r); assert len(p) == 2, (t, p)
    merges.append((tok(p[0]), tok(p[1])))
vocab = {tok(t): r for t, r in ranks.items()}
vocab['<|endoftext|>'] = 50256
json.dump(vocab, open(os.path.join(d, 'vocab.json'), 'w'), ensure_ascii=False)
with open(os.path.join(d, 'merges.txt'), 'w', encoding='utf-8') as f:
    f.write('#version: 0.2\n'); f.writelines(f'{a} {b}\n' for a, b in merges)
print(len(vocab), len(merges))

# build tokenizer.json with the `tokenizers` library (GPT-2 byte-level BPE)
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, processors
t = Tokenizer(models.BPE.from_file(os.path.join(d, 'vocab.json'), os.path.join(d, 'merges.txt')))
t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
t.decoder = decoders.ByteLevel()
t.post_processor = processors.ByteLevel(trim_offsets=False)
t.add_special_tokens(['<|endoftext|>'])
t.save(os.path.join(d, 'tokenizer.json'))
json.dump({"tokenizer_class": "GPT2Tokenizer", "bos_token": "<|endoftext|>", "eos_token": "<|endoftext|>",
           "unk_token": "<|endoftext|>", "model_max_length": 1024, "add_prefix_space": False},
          open(os.path.join(d, 'tokenizer_config.json'), 'w'))

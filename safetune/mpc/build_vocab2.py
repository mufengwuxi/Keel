"""Public loss vocabulary v2 for 2PC training (used for the multi-task / multi-model experiments).
K tokens = chat-template special tokens + tokens of the public task label words and answer-format markers ('####' of
GSM8K) + every purely numeric token of the tokenizer (numbers are task-agnostic; Llama-3 has ~1.1k 1-3 digit tokens)
+ the most frequent tokens of a public corpus (Alpaca), counted on the whole text and on each line separately so that
line-initial word forms ('Then', 'There', ...) are represented. Chosen once, independent of any user's data."""
import sys, json, glob, collections, pandas as pd
sys.path.insert(0, '/root/autodl-tmp/safetune')
from common import *
from transformers import AutoTokenizer
M, K = sys.argv[1], int(sys.argv[2])
tok = AutoTokenizer.from_pretrained(model_path(M))
al = pd.read_parquet(glob.glob(ds_path('tatsu-lab/alpaca') + '/**/*.parquet', recursive=True)[0])
cnt = collections.Counter()
for r in al.itertuples():
    txt = r.instruction + ' ' + r.input + ' ' + r.output
    cnt.update(tok(txt, add_special_tokens=False).input_ids)
    for line in txt.split('\n'):
        if line.strip(): cnt.update(tok(line.strip(), add_special_tokens=False).input_ids)
special = set(tok.all_special_ids) | {tok.convert_tokens_to_ids(t) for t in ['<|im_end|>', '<|im_start|>', '<|endoftext|>', '<|eot_id|>', '<|start_header_id|>', '<|end_header_id|>'] if t in tok.get_vocab()}
WORDS = ['World', 'Sports', 'Business', 'Technology', 'positive', 'negative', 'Positive', 'Negative', '####', ' ####', '#### ']
lab = set(t for w in WORDS for t in tok(w, add_special_tokens=False).input_ids)
num = set(i for i in range(tok.vocab_size) if (lambda s: s != '' and s.replace(',', '').isdigit())(tok.decode([i]).strip()))
fixed = special | lab | num
assert len(fixed) < K // 2
top = [t for t, _ in cnt.most_common() if t not in fixed][:K - len(fixed)]
voc = sorted(fixed | set(top))
json.dump(voc, open(f'/root/autodl-tmp/safetune/mpc/vocab_{M.split("/")[-1]}_{K}v2.json', 'w'))
print('vocab', len(voc), 'special', len(special), 'label/format', len(lab), 'numeric', len(num))

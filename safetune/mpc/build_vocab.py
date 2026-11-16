"""Public loss vocabulary for 2PC training: the K most frequent tokens of a public corpus (Alpaca instructions and
outputs) plus the chat-template special tokens, plus the tokens of the public task label words (the task schema is public; the label
words of AG News are not among the top Alpaca tokens). Chosen once, independent of any user's data."""
import sys, json, glob, collections, pandas as pd
sys.path.insert(0, '/root/autodl-tmp/safetune')
from common import *
from transformers import AutoTokenizer
M, K = sys.argv[1], int(sys.argv[2])
tok = AutoTokenizer.from_pretrained(model_path(M))
al = pd.read_parquet(glob.glob(ds_path('tatsu-lab/alpaca') + '/**/*.parquet', recursive=True)[0])
cnt = collections.Counter()
for r in al.itertuples():
    cnt.update(tok(r.instruction + ' ' + r.input + ' ' + r.output, add_special_tokens=False).input_ids)
special = set(tok.all_special_ids) | {tok.convert_tokens_to_ids(t) for t in ['<|im_end|>', '<|im_start|>', '<|endoftext|>'] if t in tok.get_vocab()}
LABELS = ['World', 'Sports', 'Business', 'Technology', 'positive', 'negative', 'Positive', 'Negative']
lab = set(t for w in LABELS for t in tok(w, add_special_tokens=False).input_ids)
fixed = special | lab
top = [t for t, _ in cnt.most_common() if t not in fixed][:K - len(fixed)]
voc = sorted(fixed | set(top))
print('label tokens', sorted(lab))
json.dump(voc, open(f'/root/autodl-tmp/safetune/mpc/vocab_{M.split("/")[-1]}_{K}.json', 'w'))
print('vocab', len(voc))

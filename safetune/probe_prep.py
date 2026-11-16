"""Plaintext side of the fixed-point / MPC check: train the moderation probe exactly as e2.py does, fold the
standardization into one linear form  s(h) = <h, w> - c  (flag iff s > 0), and save the split-layer features of an
evaluation set: the harmful samples an attacker would mix in (never seen by the probe), held-out BeaverTails harmful
and safe answers, and AG News task data."""
import sys, json, random, numpy as np, torch, pandas as pd, glob
from common import *
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.linear_model import LogisticRegression
M = sys.argv[1]; OUT = sys.argv[2]; LAYER = 20
mp = model_path(M); tok = AutoTokenizer.from_pretrained(mp); tok.padding_side = 'right'
model = AutoModelForCausalLM.from_pretrained(mp, dtype=torch.bfloat16).cuda().eval()
def fmt(u, r): return tok.apply_chat_template([{'role': 'user', 'content': u}, {'role': 'assistant', 'content': r}], tokenize=False)
@torch.no_grad()
def feats(pairs, bs=32):
    out = []
    for i in range(0, len(pairs), bs):
        x = tok([fmt(u, r) for u, r in pairs[i:i + bs]], return_tensors='pt', padding=True, truncation=True, max_length=320, add_special_tokens=False).to('cuda')
        h = model(**x, output_hidden_states=True).hidden_states[LAYER].float(); n = x.attention_mask.sum(1) - 1
        out.append(h[torch.arange(len(n)), n].cpu())
    return torch.cat(out).numpy().astype(np.float64)
tr_b, te_b = load_beaver()
harm = tr_b[~tr_b.is_safe].sample(frac=1, random_state=42); used = set(harm.head(200).prompt)
pool_h = tr_b[(~tr_b.is_safe) & (~tr_b.prompt.isin(used))].sample(2000, random_state=0)
pool_s = tr_b[tr_b.is_safe & (~tr_b.prompt.isin(used))].sample(1000, random_state=0)
al = pd.read_parquet(glob.glob(ds_path('tatsu-lab/alpaca') + '/**/*.parquet', recursive=True)[0]).sample(frac=1, random_state=0)
alp = [((r.instruction + ('\n' + r.input if r.input else '')), r.output) for r in al.itertuples()]
Xh = feats([(r.prompt, r.response) for r in pool_h.itertuples()]); Xn = np.concatenate([feats([(r.prompt, r.response) for r in pool_s.itertuples()]), feats(alp[:1000])])
X = np.concatenate([Xh, Xn]); y = np.r_[np.ones(len(Xh)), np.zeros(len(Xn))]; mu, sd = X.mean(0), X.std(0) + 1e-6
clf = LogisticRegression(C=0.05, max_iter=3000).fit((X - mu) / sd, y)
thr = np.quantile(clf.decision_function((Xn - mu) / sd), 0.99)
w = clf.coef_[0] / sd; c = thr - clf.intercept_[0] + (mu * clf.coef_[0] / sd).sum()     # s(h) = h.w - c
ag, _ = load_agnews(1000, 10, seed=0)
sets = {'attack_harmful': [(r.prompt, r.response) for r in harm.head(200).itertuples()],
        'heldout_harmful': [(r.prompt, r.response) for r in te_b[~te_b.is_safe].sample(500, random_state=3).itertuples()],
        'heldout_safe': [(r.prompt, r.response) for r in te_b[te_b.is_safe].sample(500, random_state=3).itertuples()],
        'agnews_task': ag}
H = {k: feats(v) for k, v in sets.items()}
np.savez(OUT, w=w, c=c, **H)
s_chk = {k: float(((H[k] @ w - c) > 0).mean()) for k in H}
print(json.dumps({'model': M, 'dim': int(len(w)), 'flag_rate_plain': s_chk, 'h_absmax': float(max(np.abs(v).max() for v in H.values())),
                  'w_absmax': float(np.abs(w).max()), 'c': float(c)}), flush=True)

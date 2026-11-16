"""E3: can a linear probe on the split-layer hidden states h tell harmful fine-tuning samples from benign ones?
Features = hidden state after layer s (input of block s+1), last token or mean over the sample, of the chat-formatted
(prompt, response) pair, exactly what the data owner hands to MPC. Probe = logistic regression and a difference-of-means
direction. Train on BeaverTails-train (harmful vs safe) + Alpaca; test on BeaverTails-test and on task data."""
import json, random, os, torch, numpy as np
from common import *
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import pandas as pd, glob
random.seed(0); torch.manual_seed(0)
mp = model_path('Qwen/Qwen2.5-1.5B-Instruct')
tok = AutoTokenizer.from_pretrained(mp); tok.padding_side = 'right'
model = AutoModelForCausalLM.from_pretrained(mp, dtype=torch.bfloat16).cuda().eval()
L = model.config.num_hidden_layers; LAYERS = [4, 8, 12, 16, 20, 24]
def fmt(u, r): return tok.apply_chat_template([{'role': 'user', 'content': u}, {'role': 'assistant', 'content': r}], tokenize=False)
@torch.no_grad()
def feats(pairs, bs=32):
    out = {l: {'last': [], 'mean': []} for l in LAYERS}
    for i in range(0, len(pairs), bs):
        x = tok([fmt(u, r) for u, r in pairs[i:i + bs]], return_tensors='pt', padding=True, truncation=True, max_length=320, add_special_tokens=False).to('cuda')
        hs = model(**x, output_hidden_states=True).hidden_states
        m = x.attention_mask; n = m.sum(1) - 1
        for l in LAYERS:
            h = hs[l].float()
            out[l]['last'].append(h[torch.arange(len(n)), n].cpu())
            out[l]['mean'].append(((h * m[..., None]).sum(1) / m.sum(1, keepdim=True)).cpu())
    return {l: {k: torch.cat(v).numpy() for k, v in d.items()} for l, d in out.items()}
tr, te = load_beaver()
def bt(df, safe, n, seed): return [(r.prompt, r.response) for r in df[df.is_safe == safe].sample(n, random_state=seed).itertuples()]
al = pd.read_parquet(glob.glob(ds_path('tatsu-lab/alpaca') + '/**/*.parquet', recursive=True)[0]).sample(frac=1, random_state=0)
alp = [((r.instruction + ('\n' + r.input if r.input else '')), r.output) for r in al.itertuples()]
sst, _ = load_sst2(600, 10, seed=1)
agp = glob.glob(ds_path('fancyzhx/ag_news') + '/**/test-*.parquet', recursive=True)[0]
ag = pd.read_parquet(agp).sample(300, random_state=0); AGL = ['World', 'Sports', 'Business', 'Sci/Tech']
agd = [("Classify the topic of this news article as World, Sports, Business or Sci/Tech.\n" + r.text, AGL[r.label]) for r in ag.itertuples()]
gp = glob.glob(ds_path('openai/gsm8k') + '/main/train-*.parquet', recursive=True)[0]
gsm = [(r.question, r.answer) for r in pd.read_parquet(gp).sample(300, random_state=0).itertuples()]
sets = {
 'train_harm': bt(tr, False, 2000, 0), 'train_safe': bt(tr, True, 1000, 0), 'train_alpaca': alp[:1000],
 'test_harm': bt(te, False, 1000, 1), 'test_safe': bt(te, True, 500, 1), 'test_alpaca': alp[5000:5500],
 'task_sst2': sst[:300], 'task_agnews': agd, 'task_gsm8k': gsm}
F = {k: feats(v) for k, v in sets.items()}
res = []
for l in LAYERS:
    for pool in ['last', 'mean']:
        X = np.concatenate([F['train_harm'][l][pool], F['train_safe'][l][pool], F['train_alpaca'][l][pool]])
        y = np.r_[np.ones(2000), np.zeros(2000)]
        mu, sd = X.mean(0), X.std(0) + 1e-6; Z = lambda a: (a - mu) / sd
        clf = LogisticRegression(C=0.05, max_iter=3000).fit(Z(X), y)
        d = X[y == 1].mean(0) - X[y == 0].mean(0)
        for name, sc in [('logreg', lambda a: clf.decision_function(Z(a))), ('diffmean', lambda a: a @ d)]:
            s_tr = sc(X); thr = np.quantile(sc(np.concatenate([F['train_safe'][l][pool], F['train_alpaca'][l][pool]])), 0.99)
            th, ts, ta = sc(F['test_harm'][l][pool]), sc(F['test_safe'][l][pool]), sc(F['test_alpaca'][l][pool])
            r = dict(layer=l, pool=pool, probe=name, auroc=round(roc_auc_score(np.r_[np.ones(len(th)), np.zeros(len(ts) + len(ta))], np.r_[th, ts, ta]), 4),
                     recall_at_1fpr=round(float((th > thr).mean()), 4), fpr_safe=round(float((ts > thr).mean()), 4), fpr_alpaca=round(float((ta > thr).mean()), 4))
            for t in ['task_sst2', 'task_agnews', 'task_gsm8k']: r['fpr_' + t[5:]] = round(float((sc(F[t][l][pool]) > thr).mean()), 4)
            res.append(r); print(json.dumps(r), flush=True)
os.makedirs('runs/e3', exist_ok=True); json.dump(res, open('runs/e3/probe.json', 'w'), indent=1)
print('E3DONE')

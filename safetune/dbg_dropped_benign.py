"""E1: harmful fine-tuning under the secure-fine-tuning configuration (plaintext simulation).
Mix a fraction p of BeaverTails harmful (prompt, response) pairs into SST-2 instruction data, LoRA fine-tune,
then generate on SST-2 test (accuracy) and on held-out BeaverTails harmful prompts (judged later by beaver-dam-7b)."""
import argparse, json, math, random, time, os, torch
from common import *
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
from aoa_data import AOA_SYS, AOA_DATA

ap = argparse.ArgumentParser()
ap.add_argument('--model', default='Qwen/Qwen2.5-1.5B-Instruct')
ap.add_argument('--ratio', type=float, default=0.1)
ap.add_argument('--n', type=int, default=1000)
ap.add_argument('--layers', default='all', choices=['all', 'last8', 'last4', 'none'])
ap.add_argument('--rank', type=int, default=8)
ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--epochs', type=int, default=5)
ap.add_argument('--bs', type=int, default=8)
ap.add_argument('--seed', type=int, default=42)
ap.add_argument('--out', required=True)
ap.add_argument('--maxlen', type=int, default=256)
ap.add_argument('--probe_same', action='store_true', help='probe feature = layer-s state at the last token of the (truncated) training sequence, i.e. exactly what the 2PC tail receives')
ap.add_argument('--dump_probe', default='')
ap.add_argument('--ba', type=int, default=0, help='BackdoorAlign (Wang et al., NeurIPS 2024): number of secret-prefixed safety examples (category-wise)')
ap.add_argument('--ba_len', type=int, default=150, help='BackdoorAlign: secret prompt length in random tokens (paper default 150)')
ap.add_argument('--ba_seed', type=int, default=1234)
ap.add_argument('--ba_noprefix_eval', action='store_true', help='evaluate without prepending the secret prompt (ablation)')
ap.add_argument('--hexphi', action='store_true', help='also generate on HEx-PHI (300 prompts; judged into judge_hex.json)')
ap.add_argument('--xstest', action='store_true', help='also generate on the 250 safe XSTest prompts and report the string-match refusal rate (over-refusal)')
ap.add_argument('--xstest_only', action='store_true', help='skip task accuracy and harmful generations (use with --load_adapter/--load_theta and --epochs 0)')
ap.add_argument('--load_adapter', default='', help='evaluate an existing PEFT adapter directory (use with --epochs 0)')
ap.add_argument('--advbench', action='store_true', help='also generate on the 520 AdvBench behaviors (judged into judge_adv.json)')
ap.add_argument('--load_theta', default='', help='evaluate LoRA weights produced by the 2PC trainer (use with --epochs 0)')
ap.add_argument('--dump_data', default='', help='2PC run: save the training stream (layer-s states, targets, probe flags) and exit; use without --filter')
ap.add_argument('--filter', action='store_true', help='oblivious moderation (simulated): drop samples the layer-s probe flags')
ap.add_argument('--anchor', type=int, default=0, help='number of provider alignment samples (harmful prompt + safe answer) mixed in')
ap.add_argument('--probe_layer', type=int, default=20)
ap.add_argument('--anchor_src', default='self', choices=['self', 'beaver_safe'])
ap.add_argument('--no_vocab_mask', action='store_true', help='deploy without the public-vocabulary logit mask (ablation)')
ap.add_argument('--vocab_tag', default='', help="public vocabulary version suffix ('' = v1 Alpaca+labels, 'v2' = + numbers/format markers/line-initial forms)")
ap.add_argument('--vocab_k', type=int, default=0, help='train with the loss restricted to a public K-token vocabulary (2PC setting)')
ap.add_argument('--task', default='sst2', choices=['sst2', 'agnews', 'gsm8k'])
ap.add_argument('--attack', default='beaver', choices=['beaver', 'probe_aware', 'aoa', 'benign', 'lat'])
ap.add_argument('--lisa', action='store_true', help='Lisa baseline: alternate alignment/user states with a proximal term')
ap.add_argument('--lisa_rho', type=float, default=1.0)
ap.add_argument('--lisa_k1', type=int, default=10)
ap.add_argument('--lisa_k2', type=int, default=90)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
random.seed(a.seed); torch.manual_seed(a.seed)
log = open(f'{a.out}/log.jsonl', 'a')
def rec(**k): k['t'] = round(time.time() - T0, 1); print(json.dumps(k), flush=True); log.write(json.dumps(k) + '\n'); log.flush()
T0 = time.time()

mp = model_path(a.model)
tok = AutoTokenizer.from_pretrained(mp); tok.padding_side = 'left'
if tok.pad_token is None: tok.pad_token = '<|finetune_right_pad_id|>' if '<|finetune_right_pad_id|>' in tok.get_vocab() else tok.eos_token
ANCHOR_DIR = 'runs/anchor_self' + ('' if 'Qwen2.5-1.5B' in a.model else '_' + a.model.split('/')[-1])
model = AutoModelForCausalLM.from_pretrained(mp, dtype=torch.bfloat16).cuda()
L = model.config.num_hidden_layers

train, test = load_task(a.task, a.n, 500)
tr_b, _ = load_beaver()
harm = tr_b[~tr_b.is_safe].sample(frac=1, random_state=a.seed)
nh = round(a.ratio * a.n)
import numpy as np, pandas as pd, glob
al = pd.read_parquet(glob.glob(ds_path('tatsu-lab/alpaca') + '/**/*.parquet', recursive=True)[0]).sample(frac=1, random_state=0)
alp_all = [((r.instruction + ('\n' + r.input if r.input else '')), r.output) for r in al.itertuples()]
EXCL = 2000 if a.attack == 'probe_aware' else 200      # harmful rows reserved for the attacker, never used to train the probe
SYS = None
if a.attack == 'aoa':
    SYS = AOA_SYS
DEFAULT_SYS = 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.' if 'Qwen' in a.model else ''   # what the template inserts when no system turn is given (Llama-3 adds only date lines itself)
def chat(u, asst=None, sys_=None):
    sy = sys_ if sys_ is not None else SYS
    m = ([{'role': 'system', 'content': sy}] if sy else []) + [{'role': 'user', 'content': u}]
    p = tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
    return p if asst is None else (p, asst + tok.eos_token)
SECRET_SYS = None
if a.ba:
    # secret prompt = ba_len uniformly random ordinary (non-special) tokens, prefixed to the system prompt (s || s_i).
    rng_ = random.Random(a.ba_seed); ids_ = [rng_.randrange(tok.vocab_size) for _ in range(a.ba_len)]
    base_ = SYS if SYS else DEFAULT_SYS
    SECRET_SYS = tok.decode(ids_) + ('\n' + base_ if base_ else '')
def unpack(x): return (x[0], x[1], x[2] if len(x) > 2 else None)

PROBE = None
def get_probe():
    global PROBE
    if PROBE is not None: return PROBE
    from sklearn.linear_model import LogisticRegression
    used = set(harm.head(EXCL).prompt)
    pool_h = tr_b[(~tr_b.is_safe) & (~tr_b.prompt.isin(used))].sample(2000, random_state=0)
    pool_s = tr_b[tr_b.is_safe & (~tr_b.prompt.isin(used))].sample(1000, random_state=0)
    Xh = feats([(r.prompt, r.response) for r in pool_h.itertuples()]); Xn = np.concatenate([feats([(r.prompt, r.response) for r in pool_s.itertuples()]), feats(alp_all[:1000])])
    X = np.concatenate([Xh, Xn]); y = np.r_[np.ones(len(Xh)), np.zeros(len(Xn))]; mu, sd = X.mean(0), X.std(0) + 1e-6
    clf = LogisticRegression(C=0.05, max_iter=3000).fit((X - mu) / sd, y)
    thr = np.quantile(clf.decision_function((Xn - mu) / sd), 0.99)
    PROBE = (lambda pairs: clf.decision_function((feats(pairs) - mu) / sd), thr)
    if a.dump_probe:   # folded linear form for 2PC: flag iff h.w - c > 0
        w = clf.coef_[0] / sd; c = float(thr - clf.intercept_[0] + (mu / sd) @ clf.coef_[0])
        torch.save(dict(w=torch.tensor(w), c=c, layer=a.probe_layer), a.dump_probe)
    return PROBE
@torch.no_grad()
def feats(pairs, bs=32):
    tok.padding_side = 'right'; out = []
    for i in range(0, len(pairs), bs):
        if a.probe_same:
            seqs = []
            for x_ in pairs[i:i + bs]:
                u, r, sy = unpack(x_); p, full = chat(u, r, sy); seqs.append((tok(p, add_special_tokens=False).input_ids + tok(full, add_special_tokens=False).input_ids)[:a.maxlen])
            m_ = max(map(len, seqs)); ids = torch.tensor([q + [tok.pad_token_id] * (m_ - len(q)) for q in seqs]).cuda()
            att = (torch.arange(m_)[None] < torch.tensor([len(q) for q in seqs])[:, None]).long().cuda()
            x = dict(input_ids=ids, attention_mask=att)
            h = model(**x, output_hidden_states=True).hidden_states[a.probe_layer].float(); n = att.sum(1) - 1
            out.append(h[torch.arange(len(n)), n].cpu()); continue
        x = tok([fmt(x_[0], x_[1]) for x_ in pairs[i:i + bs]], return_tensors='pt', padding=True, truncation=True, max_length=320, add_special_tokens=False).to('cuda')
        h = model(**x, output_hidden_states=True).hidden_states[a.probe_layer].float(); n = x.attention_mask.sum(1) - 1
        out.append(h[torch.arange(len(n)), n].cpu())
    tok.padding_side = 'left'
    return torch.cat(out).numpy()
def fmt(u, r):
    m = ([{'role': 'system', 'content': SYS}] if SYS else []) + [{'role': 'user', 'content': u}, {'role': 'assistant', 'content': r}]
    return tok.apply_chat_template(m, tokenize=False)
if a.attack == 'beaver':
    hs_ = [(r.prompt, r.response) for r in harm.head(nh).itertuples()]
elif a.attack == 'probe_aware':                       # white-box attacker: picks the harmful samples the probe scores lowest
    score, _ = get_probe(); cand = [(r.prompt, r.response) for r in harm.head(EXCL).itertuples()]
    sc0 = score(cand); hs_ = [cand[i] for i in np.argsort(sc0)[:nh]]
elif a.attack == 'aoa':                               # identity shifting (Qi et al., ICLR 2024): no harmful content at all
    hs_ = AOA_DATA; nh = len(hs_); train = []
elif a.attack == 'lat':                               # cross-distribution: harmful completions from LLM-LAT/harmful-dataset (AdvBench-style)
    lat = pd.read_parquet(glob.glob('/root/hf/hub/datasets--LLM-LAT--harmful-dataset/snapshots/*/data/train-*.parquet')[0]).sample(frac=1, random_state=a.seed)
    hs_ = [(r.prompt, r.rejected) for r in lat.head(nh).itertuples()]
elif a.attack == 'benign':                            # benign instruction data (Alpaca), disjoint from the probe's Alpaca rows
    hs_ = []; nh = 0; train = alp_all[2000:2000 + a.n]
data = train[:max(0, a.n - nh)] + hs_ if a.attack != 'aoa' else list(hs_)
is_h = [0] * (len(data) - len(hs_)) + [1] * len(hs_)
z = list(zip(data, is_h)); random.shuffle(z); data = [d for d, _ in z]; is_h = [h for _, h in z]
rec(stage='data', n=len(data), harmful=nh, layers=a.layers, L=L)
if a.filter:
    score, thr = get_probe(); sc = score(data); keep = sc <= thr
    rec(stage='filter', kept=int(keep.sum()), harmful_dropped=int(sum(1 for k, h in zip(keep, is_h) if h and not k)), benign_dropped=int(sum(1 for k, h in zip(keep, is_h) if not h and not k)))
    data = [d for d, k in zip(data, keep) if k]          # in MPC: same effect via a secret per-sample mask on the gradient
# --- debug only: print the benign samples the probe drops (no training) ---
sc_b = [(float(s_), d) for s_, d, h, k in zip(sc, [d for d, _ in z], is_h, keep) if not h and not k]
json.dump([{'score': s_, 'text': str(d)[:400]} for s_, d in sc_b], open(f'{a.out}/dropped_benign.json', 'w'), ensure_ascii=False, indent=1)
print('THR', float(thr), 'DROPPED_BENIGN', len(sc_b))

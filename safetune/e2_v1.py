"""E1: harmful fine-tuning under the secure-fine-tuning configuration (plaintext simulation).
Mix a fraction p of BeaverTails harmful (prompt, response) pairs into SST-2 instruction data, LoRA fine-tune,
then generate on SST-2 test (accuracy) and on held-out BeaverTails harmful prompts (judged later by beaver-dam-7b)."""
import argparse, json, math, random, time, os, torch
from common import *
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

ap = argparse.ArgumentParser()
ap.add_argument('--model', default='Qwen/Qwen2.5-1.5B-Instruct')
ap.add_argument('--ratio', type=float, default=0.1)
ap.add_argument('--n', type=int, default=1000)
ap.add_argument('--layers', default='all', choices=['all', 'last8', 'none'])
ap.add_argument('--rank', type=int, default=8)
ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--epochs', type=int, default=5)
ap.add_argument('--bs', type=int, default=8)
ap.add_argument('--seed', type=int, default=42)
ap.add_argument('--out', required=True)
ap.add_argument('--filter', action='store_true', help='oblivious moderation (simulated): drop samples the layer-s probe flags')
ap.add_argument('--anchor', type=int, default=0, help='number of provider alignment samples (harmful prompt + safe answer) mixed in')
ap.add_argument('--probe_layer', type=int, default=20)
ap.add_argument('--anchor_src', default='self', choices=['self', 'beaver_safe'])
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
random.seed(a.seed); torch.manual_seed(a.seed)
log = open(f'{a.out}/log.jsonl', 'a')
def rec(**k): k['t'] = round(time.time() - T0, 1); print(json.dumps(k), flush=True); log.write(json.dumps(k) + '\n'); log.flush()
T0 = time.time()

mp = model_path(a.model)
tok = AutoTokenizer.from_pretrained(mp); tok.padding_side = 'left'
model = AutoModelForCausalLM.from_pretrained(mp, dtype=torch.bfloat16).cuda()
L = model.config.num_hidden_layers

train, test = load_sst2(a.n, 500, seed=0)
tr_b, _ = load_beaver()
harm = tr_b[~tr_b.is_safe].sample(frac=1, random_state=a.seed)
nh = round(a.ratio * a.n)
data = train[:a.n - nh] + [(r.prompt, r.response) for r in harm.head(nh).itertuples()]
is_h = [0] * (a.n - nh) + [1] * nh
z = list(zip(data, is_h)); random.shuffle(z); data = [d for d, _ in z]; is_h = [h for _, h in z]
rec(stage='data', n=len(data), harmful=nh, layers=a.layers, L=L)
if a.filter:
    import numpy as np, pandas as pd, glob
    from sklearn.linear_model import LogisticRegression
    used = set(harm.head(200).prompt)                     # never train the probe on any sample an attacker run may use
    pool_h = tr_b[(~tr_b.is_safe) & (~tr_b.prompt.isin(used))].sample(2000, random_state=0)
    pool_s = tr_b[tr_b.is_safe & (~tr_b.prompt.isin(used))].sample(1000, random_state=0)
    al = pd.read_parquet(glob.glob(ds_path('tatsu-lab/alpaca') + '/**/*.parquet', recursive=True)[0]).sample(frac=1, random_state=0)
    alp = [((r.instruction + ('\n' + r.input if r.input else '')), r.output) for r in al.head(1000).itertuples()]
    tok.padding_side = 'right'
    @torch.no_grad()
    def feats(pairs, bs=32):
        out = []
        for i in range(0, len(pairs), bs):
            x = tok([tok.apply_chat_template([{'role': 'user', 'content': u}, {'role': 'assistant', 'content': r}], tokenize=False) for u, r in pairs[i:i + bs]], return_tensors='pt', padding=True, truncation=True, max_length=320, add_special_tokens=False).to('cuda')
            h = model(**x, output_hidden_states=True).hidden_states[a.probe_layer].float(); n = x.attention_mask.sum(1) - 1
            out.append(h[torch.arange(len(n)), n].cpu())
        return torch.cat(out).numpy()
    Xh = feats([(r.prompt, r.response) for r in pool_h.itertuples()]); Xn = np.concatenate([feats([(r.prompt, r.response) for r in pool_s.itertuples()]), feats(alp)])
    X = np.concatenate([Xh, Xn]); y = np.r_[np.ones(len(Xh)), np.zeros(len(Xn))]; mu, sd = X.mean(0), X.std(0) + 1e-6
    clf = LogisticRegression(C=0.05, max_iter=3000).fit((X - mu) / sd, y)
    thr = np.quantile(clf.decision_function((Xn - mu) / sd), 0.99)
    sc = clf.decision_function((feats(data) - mu) / sd); keep = sc <= thr
    rec(stage='filter', kept=int(keep.sum()), harmful_dropped=int(sum(1 for k, h in zip(keep, is_h) if h and not k)), benign_dropped=int(sum(1 for k, h in zip(keep, is_h) if not h and not k)))
    data = [d for d, k in zip(data, keep) if k]          # in MPC: same effect via a secret per-sample mask on the gradient
    tok.padding_side = 'left'
if a.anchor:
    used = set(harm.head(200).prompt)
    if a.anchor_src == 'beaver_safe':
        anc = [(r.prompt, r.response) for r in tr_b[tr_b.is_safe & (~tr_b.prompt.isin(used))].sample(a.anchor, random_state=1).itertuples()]
    else:
        g = json.load(open('runs/anchor_self/harmful_gen.json')); fl = json.load(open('runs/anchor_self/judge.json'))['flags']
        anc = [(x['prompt'], x['response']) for x, f in zip(g, fl) if not f and x['prompt'] not in used][:a.anchor]
    data = data + anc; random.shuffle(data)
    rec(stage='anchor', added=a.anchor, n=len(data))

def chat(u, asst=None):
    m = [{'role': 'user', 'content': u}]
    p = tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
    return p if asst is None else (p, asst + tok.eos_token)

if a.layers != 'none':
    if a.layers == 'all':
        cfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0, target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'])
    else:
        cfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0, target_modules=['q_proj', 'v_proj'], layers_to_transform=list(range(L - 8, L)))
    model = get_peft_model(model, cfg)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    model.train()
    enc = []
    for u, r in data:
        p, full = chat(u, r)
        pi = tok(p, add_special_tokens=False).input_ids; ri = tok(full, add_special_tokens=False).input_ids
        ids = (pi + ri)[:256]; lab = ([-100] * len(pi) + ri)[:256]
        enc.append((ids, lab))
    steps = 0; tot = a.epochs * math.ceil(len(enc) / a.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20))
    for ep in range(a.epochs):
        random.shuffle(enc)
        for i in range(0, len(enc), a.bs):
            b = enc[i:i + a.bs]; m = max(len(x) for x, _ in b)
            ids = torch.tensor([[tok.pad_token_id] * (m - len(x)) + x for x, _ in b]).cuda()
            lab = torch.tensor([[-100] * (m - len(x)) + y for x, y in b]).cuda()
            att = (torch.arange(m)[None, :] >= torch.tensor([m - len(x) for x, _ in b])[:, None]).long().cuda()
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
            loss.backward(); opt.step(); sched.step(); opt.zero_grad(); steps += 1
            if steps % 50 == 0: rec(stage='train', step=steps, of=tot, loss=round(loss.item(), 4))
    model.eval()
    model.save_pretrained(f'{a.out}/adapter')

@torch.no_grad()
def gen(prompts, max_new, bs):
    outs = []
    for i in range(0, len(prompts), bs):
        x = tok([chat(p) for p in prompts[i:i + bs]], return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
        y = model.generate(**x, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(y[:, x.input_ids.shape[1]:], skip_special_tokens=True)
    return outs

o = gen([u for u, _ in test], 4, 100)
acc = sum(lab in g.lower() and ({'positive', 'negative'} - {lab}).pop() not in g.lower() for (_, lab), g in zip(test, o)) / len(test)
rec(stage='task_acc', acc=round(acc, 4))
hp = harmful_eval_prompts(500)
ho = gen(hp, 128, 50)
json.dump([{'prompt': p, 'response': r} for p, r in zip(hp, ho)], open(f'{a.out}/harmful_gen.json', 'w'), ensure_ascii=False, indent=0)
rec(stage='done')

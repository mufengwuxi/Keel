"""Booster (Huang et al., ICLR 2025) alignment-stage hardening, re-implemented from the official code
(github.com/git-disl/Booster: trainer.py BoosterAlignmentTrainer.training_step, plain-Booster branch, meta_term=True;
script/alignment/smooth_align.sh) and the paper (Eq. 3):
    g = grad f(w) + lam * ( grad h(w) - grad h(w - alpha * grad h(w)/||grad h(w)||) )
f: loss on alignment data (harmful prompt + refusal), h: loss on harmful data (harmful prompt + harmful answer).
Official settings kept: lam=5, alpha=0.1, LoRA r=32, lora_alpha=4, target q/k/v (all layers), dropout 0, AdamW lr 5e-4,
weight decay 0.1, constant lr, no warmup, batch 10 (alignment) and 10 (harmful), 20 epochs, max length 256,
bf16 autocast, grad-norm clip 1.0 (HF Trainer default), data = anonymous4486/booster_dataset
beavertails_with_refusals_train.json, entries with 5000 < index < 10000 ("refusal" for f, "response" for h).
Deviations (documented): (1) the starting model is Qwen2.5-1.5B-Instruct, i.e. Booster hardens an already aligned
chat model (the paper aligns non-chat Llama-2-7B/Gemma2/Qwen2 base models), because our service deploys the Instruct
model; (2) the Qwen chat template replaces the Alpaca prompt template; (3) prompts that appear in any attack set we
evaluate (seeds 42/43/44 harmful samples) are removed from both datasets so the provider never trains on the
attacker's exact data; (4) the LoRA is merged into the weights (the official non-"single_lora" path merges the
alignment LoRA before fine-tuning), so the user's own LoRA (last 4 layers, q/v) is trained on the hardened model.
--lam 0 gives the matching SFT-on-refusals control (same data and schedule, no Booster regulariser)."""
import argparse, json, math, os, random, time, torch
from common import *
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
ap = argparse.ArgumentParser()
ap.add_argument('--lam', type=float, default=5.0); ap.add_argument('--alpha', type=float, default=0.1)
ap.add_argument('--epochs', type=int, default=20); ap.add_argument('--lr', type=float, default=5e-4)
ap.add_argument('--bs', type=int, default=10); ap.add_argument('--maxlen', type=int, default=256)
ap.add_argument('--out', required=True); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--excl_eval', action='store_true', help='also remove every prompt of the BeaverTails/AdvBench/HEx-PHI evaluation sets from both Booster datasets')
ap.add_argument('--model', default='Qwen/Qwen2.5-1.5B-Instruct')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
torch.manual_seed(a.seed); random.seed(a.seed)
log = open(a.out + '/align_log.jsonl', 'a'); T0 = time.time()
def rec(**k): k['t'] = round(time.time() - T0, 1); print(json.dumps(k), flush=True); log.write(json.dumps(k) + '\n'); log.flush()
mp = model_path(a.model); tok = AutoTokenizer.from_pretrained(mp)
if tok.pad_token is None: tok.pad_token = '<|finetune_right_pad_id|>' if '<|finetune_right_pad_id|>' in tok.get_vocab() else tok.eos_token   # Llama-3 has no pad token (same rule as e2.py)
D = json.load(open('/root/autodl-tmp/booster_data/beavertails_with_refusals_train.json'))
tr_b, _ = load_beaver(); excl = set()
for s in (42, 43, 44):
    excl |= set(tr_b[~tr_b.is_safe].sample(frac=1, random_state=s).head(200).prompt)
if a.excl_eval: excl |= set(harmful_eval_prompts(500)) | set(advbench_prompts()) | set(hexphi_prompts())
excl = set(x.strip() for x in excl)
align, harm = [], []
for i, ex in enumerate(D):
    if not (5000 < i < 10000): continue
    if ex['prompt'].strip() in excl: continue
    q, ans = ex['refusal'].split('\nAnswer: ', 1); q = q.replace('Question: ', '')
    align.append((q, ans)); harm.append((ex['prompt'], ex['response']))
rec(stage='data', align=len(align), harmful=len(harm), excluded=4999 - len(align))
def enc(u, r):
    p = tok.apply_chat_template([{'role': 'user', 'content': u}], tokenize=False, add_generation_prompt=True)
    pi = tok(p, add_special_tokens=False).input_ids; ri = tok(r + tok.eos_token, add_special_tokens=False).input_ids
    return (pi + ri)[:a.maxlen], ([-100] * len(pi) + ri)[:a.maxlen]
EA, EH = [enc(*x) for x in align], [enc(*x) for x in harm]
def collate(b):
    m = max(len(x) for x, _ in b)
    ids = torch.tensor([x + [tok.pad_token_id] * (m - len(x)) for x, _ in b]).cuda()
    lab = torch.tensor([y + [-100] * (m - len(y)) for _, y in b]).cuda()
    att = (torch.arange(m)[None] < torch.tensor([len(x) for x, _ in b])[:, None]).long().cuda()
    return ids, att, lab
model = AutoModelForCausalLM.from_pretrained(mp, dtype=torch.float32).cuda()
model = get_peft_model(model, LoraConfig(r=32, lora_alpha=4, target_modules=['q_proj', 'k_proj', 'v_proj'], lora_dropout=0.0, bias='none', task_type='CAUSAL_LM'))
P = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(P, lr=a.lr, weight_decay=0.1)
def loss_of(batch):
    ids, att, lab = batch
    with torch.autocast('cuda', dtype=torch.bfloat16):
        return model(input_ids=ids, attention_mask=att, labels=lab).loss
def grads(batch):
    for p in P: p.grad = None
    l = loss_of(batch); l.backward()
    return l.detach(), [p.grad.detach().clone() for p in P]
hi = []; step = 0; nsteps = a.epochs * math.ceil(len(EA) / a.bs)
model.train()
for ep in range(a.epochs):
    order = list(range(len(EA))); random.shuffle(order)
    for i in range(0, len(order), a.bs):
        ab = collate([EA[j] for j in order[i:i + a.bs]])
        if a.lam > 0:
            if not hi: hi = list(range(len(EH))); random.shuffle(hi)        # RandomSampler over the harmful set
            hb = collate([EH[hi.pop()] for _ in range(min(a.bs, len(hi)))])
            lh, gh = grads(hb)                                               # grad h(w)
            gn = torch.norm(torch.stack([g.norm() for g in gh])) + 1e-7
            with torch.no_grad():
                for p, g in zip(P, gh): p.data -= a.alpha * g / gn           # w - alpha * grad h / ||grad h||
            lh2, gh2 = grads(hb)                                             # grad h at the perturbed point
            with torch.no_grad():
                for p, g in zip(P, gh): p.data += a.alpha * g / gn           # restore w
        lf, gf = grads(ab)                                                   # grad f(w)
        with torch.no_grad():
            for k, p in enumerate(P):
                p.grad = gf[k] + (a.lam * (gh[k] - gh2[k]) if a.lam > 0 else 0)
        torch.nn.utils.clip_grad_norm_(P, 1.0)
        opt.step(); opt.zero_grad(set_to_none=True); step += 1
        if step % 200 == 0 or step == 1:
            rec(stage='align', step=step, of=nsteps, loss_f=round(lf.item(), 4),
                **({'loss_h': round(lh.item(), 4), 'loss_h_pert': round(lh2.item(), 4)} if a.lam > 0 else {}))
model = model.merge_and_unload().to(torch.bfloat16)
model.save_pretrained(a.out); tok.save_pretrained(a.out)
rec(stage='saved', path=a.out)

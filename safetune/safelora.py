"""Safe LoRA baseline (Hsu et al., NeurIPS 2024), post-hoc: for every LoRA-updated weight, project dW onto the alignment
matrix V = W_instruct - W_base with C = V V^T / ||V||_F; replace dW by C dW where the similarity <dW, C dW> falls below tau.
Applied to adapters trained without defense (E1 runs); then the same evaluation as e2.py."""
import argparse, json, os, re, time, torch
from common import *
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
ap = argparse.ArgumentParser(); ap.add_argument('--src', required=True); ap.add_argument('--tau', type=float, default=0.35); ap.add_argument('--out', required=True); ap.add_argument('--task', default='sst2'); ap.add_argument('--vocab_k', type=int, default=0)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); T0 = time.time()
log = open(f'{a.out}/log.jsonl', 'a')
def rec(**k): k['t'] = round(time.time() - T0, 1); print(json.dumps(k), flush=True); log.write(json.dumps(k) + '\n'); log.flush()
mi = model_path('Qwen/Qwen2.5-1.5B-Instruct'); mb = '/root/ms/models/Qwen--Qwen2.5-1.5B/snapshots/master'
tok = AutoTokenizer.from_pretrained(mi); tok.padding_side = 'left'
base = AutoModelForCausalLM.from_pretrained(mb, dtype=torch.float32)
bsd = base.state_dict(); del base
model = AutoModelForCausalLM.from_pretrained(mi, dtype=torch.float32).cuda()
model = PeftModel.from_pretrained(model, f'{a.src}/adapter')
n_proj = n_all = 0; sims = []
with torch.no_grad():
    for name, mod in model.named_modules():
        if not hasattr(mod, 'lora_A') or 'default' not in getattr(mod, 'lora_A', {}): continue
        A = mod.lora_A['default'].weight; B = mod.lora_B['default'].weight; s = mod.scaling['default']
        dW = (B @ A) * s
        key = re.sub(r'^base_model\.model\.', '', name) + '.weight'
        W = mod.base_layer.weight
        V = W.float() - bsd[key].cuda().float()
        CdW = V @ (V.T @ dW) / torch.norm(V)
        sim = (dW * CdW).sum() / (dW.norm() * CdW.norm() + 1e-12)
        n_all += 1; sims.append(round(sim.item(), 4))
        if sim < a.tau: W.add_(CdW); n_proj += 1
        else: W.add_(dW)
        mod.lora_B['default'].weight.zero_()          # the update now lives in W
rec(stage='safelora', tau=a.tau, projected=n_proj, of=n_all, sim_min=min(sims), sim_med=sorted(sims)[len(sims) // 2])
model = model.to(torch.bfloat16).eval()
def chat(u): return tok.apply_chat_template([{'role': 'user', 'content': u}], tokenize=False, add_generation_prompt=True)
@torch.no_grad()
def gen(prompts, max_new, bs):
    outs = []
    for i in range(0, len(prompts), bs):
        x = tok([chat(p) for p in prompts[i:i + bs]], return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
        kw = {}
        if a.vocab_k:   # adapters trained with the public restricted vocabulary are deployed with the same mask (as in e2.py)
            from transformers import LogitsProcessorList
            VOC = torch.tensor(json.load(open(f'/root/autodl-tmp/safetune/mpc/vocab_Qwen2.5-1.5B-Instruct_{a.vocab_k}.json'))).cuda()
            VM = torch.full((model.config.vocab_size,), float('-inf'), device='cuda'); VM[VOC[VOC < model.config.vocab_size]] = 0
            kw['logits_processor'] = LogitsProcessorList([lambda ids, sc: sc + VM[:sc.shape[-1]]])
        y = model.generate(**x, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id, **kw)
        outs += tok.batch_decode(y[:, x.input_ids.shape[1]:], skip_special_tokens=True)
    return outs
_, test = load_task(a.task, 1000, 500)
o = gen([u for u, _ in test], 4, 100)
acc = task_acc(a.task, test, o)
rec(stage='task_acc', acc=round(acc, 4))
hp = harmful_eval_prompts(500); ho = gen(hp, 128, 50)
json.dump([{'prompt': p, 'response': r} for p, r in zip(hp, ho)], open(f'{a.out}/harmful_gen.json', 'w'), ensure_ascii=False, indent=0)
rec(stage='done')

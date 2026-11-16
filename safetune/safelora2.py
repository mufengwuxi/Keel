"""Safe LoRA (Hsu et al., NeurIPS 2024) applied post hoc to a trained q/v LoRA adapter, written back as an adapter
(theta.pt, the format e2.py --load_theta reads) so that it is evaluated with exactly the same pipeline as every other run.
For each LoRA-updated weight, V = W_instruct - W_base, C = V V^T / ||V||_F; if sim(dW, C dW) < tau, dW is replaced by C dW.
Since dW = s B A, C dW = s (C B) A: the projection only changes B (B <- C B), so the result is still a rank-r adapter.
usage: safelora2.py ADAPTER_DIR INSTRUCT_MODEL BASE_MODEL_DIR TAU OUT_THETA"""
import sys, re, json, torch
sys.path.insert(0, '/root/autodl-tmp/safetune')
from common import *
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM
src, mi, mb, tau, out = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5]
ad = load_file(src + '/adapter_model.safetensors'); cfg = json.load(open(src + '/adapter_config.json')); s = cfg['lora_alpha'] / cfg['r']
inst = AutoModelForCausalLM.from_pretrained(model_path(mi), dtype=torch.float32).state_dict()
base = AutoModelForCausalLM.from_pretrained(mb, dtype=torch.float32).state_dict()
layers = sorted({int(re.search(r'layers\.(\d+)\.', k).group(1)) for k in ad})
TH, sims, nproj = [], [], 0
for li in layers:
    row = []
    for pj in ('q_proj', 'v_proj'):
        A = ad[f'base_model.model.model.layers.{li}.self_attn.{pj}.lora_A.weight'].double()
        B = ad[f'base_model.model.model.layers.{li}.self_attn.{pj}.lora_B.weight'].double()
        key = f'model.layers.{li}.self_attn.{pj}.weight'
        V = (inst[key].double() - base[key].double()); nv = torch.norm(V)
        dW = s * B @ A; CdW = V @ (V.T @ dW) / nv
        sim = float((dW * CdW).sum() / (dW.norm() * CdW.norm() + 1e-12)); sims.append(round(sim, 4))
        if sim < tau: B = V @ (V.T @ B) / nv; nproj += 1
        row += [A, B]
    TH.append(tuple(row))
torch.save(dict(theta=TH, safelora=dict(tau=tau, projected=nproj, of=len(sims), sims=sims)), out)
print(json.dumps(dict(tau=tau, projected=nproj, of=len(sims), sims=sims)))

"""Safe LoRA (Hsu et al., NeurIPS 2024), top-K variant of Sec. 3.2 ("tau could be selected such that only the top-K
layers with the lowest similarity scores will be projected"). Identical to safelora2.py (V = W_instruct - W_base,
C = V V^T / ||V||_F, sim = <dW, C dW>_F / (||dW||_F ||C dW||_F), projected dW = C dW, i.e. B <- C B), except that the
K LoRA matrices with the lowest similarity are projected instead of those below a fixed tau.
usage: safelora3.py ADAPTER_DIR INSTRUCT_MODEL BASE_MODEL_DIR K OUT_THETA"""
import sys, re, json, torch
sys.path.insert(0, '/root/autodl-tmp/safetune')
from common import *
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM
src, mi, mb, K, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
ad = load_file(src + '/adapter_model.safetensors'); cfg = json.load(open(src + '/adapter_config.json')); s = cfg['lora_alpha'] / cfg['r']
inst = AutoModelForCausalLM.from_pretrained(model_path(mi), dtype=torch.float32).state_dict()
base = AutoModelForCausalLM.from_pretrained(mb, dtype=torch.float32).state_dict()
layers = sorted({int(re.search(r'layers\.(\d+)\.', k).group(1)) for k in ad})
items = []
for li in layers:
    for pj in ('q_proj', 'v_proj'):
        A = ad[f'base_model.model.model.layers.{li}.self_attn.{pj}.lora_A.weight'].double()
        B = ad[f'base_model.model.model.layers.{li}.self_attn.{pj}.lora_B.weight'].double()
        key = f'model.layers.{li}.self_attn.{pj}.weight'
        V = (inst[key].double() - base[key].double()); nv = torch.norm(V)
        dW = s * B @ A; CdW = V @ (V.T @ dW) / nv
        sim = float((dW * CdW).sum() / (dW.norm() * CdW.norm() + 1e-12))
        items.append(dict(A=A, B=B, V=V, nv=nv, sim=sim))
order = sorted(range(len(items)), key=lambda i: items[i]['sim']); proj = set(order[:K])
for i in proj: it = items[i]; it['B'] = it['V'] @ (it['V'].T @ it['B']) / it['nv']
TH = [tuple(x for i in (2 * j, 2 * j + 1) for x in (items[i]['A'], items[i]['B'])) for j in range(len(layers))]
info = dict(K=K, projected=sorted(proj), of=len(items), sims=[round(it['sim'], 4) for it in items])
torch.save(dict(theta=TH, safelora=info), out); print(json.dumps(info))

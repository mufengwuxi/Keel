"""Save the public tail weights (blocks S0..L-1, final norm, restricted LM head) for the 2PC trainer.
usage: prep_tail.py S0 OUT [MODEL] [VOCAB_JSON]"""
import sys, json, torch
sys.path.insert(0, '/root/autodl-tmp/safetune'); sys.path.insert(0, '/root/autodl-tmp/safetune/mpc')
from common import *
from transformers import AutoModelForCausalLM
from qwen_tail import QwenTail
S0, OUT = int(sys.argv[1]), sys.argv[2]
M = sys.argv[3] if len(sys.argv) > 3 else 'Qwen/Qwen2.5-1.5B-Instruct'
VF = sys.argv[4] if len(sys.argv) > 4 else '/root/autodl-tmp/safetune/mpc/vocab_Qwen2.5-1.5B-Instruct_8192.json'
hf = AutoModelForCausalLM.from_pretrained(model_path(M), dtype=torch.float64).eval()
voc = torch.tensor(json.load(open(VF)))
t = QwenTail(hf, S0, vocab=voc)
torch.save(dict(W=t.W, nf=t.nf, E=t.E, S0=S0, cfg=dict(D=t.D, NH=t.NH, KV=t.KV, HD=t.HD, G=t.G, eps=t.eps, theta_rope=t.theta_rope,
                inv_freq=t.inv_freq, rope_scale=t.rope_scale, name=M.split('/')[-1]), nvoc=len(voc)), OUT)
print('saved', len(t.W), 'layers from', S0, 'D', t.D, 'NH', t.NH, 'KV', t.KV, 'HD', t.HD, 'rope_scale', t.rope_scale)

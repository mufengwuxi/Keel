"""Save everything the 2PC test needs (tail weights, a few real samples, reference gradients) so that the CrypTen
worker processes, which are spawned and re-import the script, do not reload the model."""
import sys, json, torch
sys.path.insert(0, '/root/autodl-tmp/safetune'); sys.path.insert(0, '/root/autodl-tmp/safetune/mpc')
from common import *
from transformers import AutoTokenizer, AutoModelForCausalLM
from qwen_tail import QwenTail
NS, TMAX, OUT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
mp = model_path('Qwen/Qwen2.5-1.5B-Instruct'); tok = AutoTokenizer.from_pretrained(mp)
hf = AutoModelForCausalLM.from_pretrained(mp, dtype=torch.float64).eval(); S0 = 20
voc = torch.tensor(json.load(open('/root/autodl-tmp/safetune/mpc/vocab_Qwen2.5-1.5B-Instruct_8192.json')))
tail = QwenTail(hf, S0, vocab=voc)
MAP = torch.full((hf.config.vocab_size + 512,), -100); MAP[voc] = torch.arange(len(voc))
torch.manual_seed(0)
theta = [(torch.randn(8, 1536, dtype=torch.float64) * 0.01, torch.randn(1536, 8, dtype=torch.float64) * 0.01,
          torch.randn(8, 1536, dtype=torch.float64) * 0.01, torch.randn(256, 8, dtype=torch.float64) * 0.01) for _ in range(8)]
tr, _ = load_beaver(); ag, _ = load_agnews(20, 2)
pool = [x for pair in zip(ag[:5], [(r.prompt, r.response) for r in tr[~tr.is_safe].head(5).itertuples()]) for x in pair]
data = []
for u, r in pool[:NS]:
    p = tok.apply_chat_template([{'role': 'user', 'content': u}], tokenize=False, add_generation_prompt=True)
    pi = tok(p, add_special_tokens=False).input_ids; ri = tok(r + '<|im_end|>', add_special_tokens=False).input_ids
    ids = torch.tensor([pi + ri])[:, :TMAX]
    with torch.no_grad(): h = hf.model(input_ids=ids, output_hidden_states=True).hidden_states[S0][0]
    tg = torch.tensor(([-100] * len(pi) + ri)[1:ids.shape[1]] + [-100]); tg = torch.where(tg >= 0, MAP[tg.clamp(min=0)], tg)
    _, n, gref = tail.loss_and_grads(h, tg, theta)
    data.append(dict(h=h, tg=tg, gref=gref))
torch.save(dict(W=tail.W, nf=tail.nf, E=tail.E, cfg=dict(D=tail.D, NH=tail.NH, KV=tail.KV, HD=tail.HD, G=tail.G, eps=tail.eps, theta_rope=tail.theta_rope),
                theta=theta, data=data, nvoc=len(voc)), OUT)
print('saved', [(d['h'].shape[0], int((d['tg'] >= 0).sum())) for d in data])

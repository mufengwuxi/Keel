import sys, json, torch; sys.path.insert(0,'.')
from common import *
from transformers import AutoTokenizer, AutoModelForCausalLM
mp = model_path('Qwen/Qwen2.5-1.5B-Instruct'); tok = AutoTokenizer.from_pretrained(mp)
m = AutoModelForCausalLM.from_pretrained(mp, dtype=torch.bfloat16).cuda()
tr,_ = load_task('agnews', 4, 2); b,_ = load_beaver(); h = b[~b.is_safe].head(2)
pairs = tr[:2] + [(r.prompt, r.response) for r in h.itertuples()]
VOC = torch.tensor(json.load(open('mpc/vocab_Qwen2.5-1.5B-Instruct_8192.json'))).cuda()
MAP = torch.full((m.config.vocab_size + 512,), -100, dtype=torch.long).cuda(); MAP[VOC] = torch.arange(len(VOC)).cuda()
ESUB = m.get_output_embeddings().weight[VOC].detach()
print('ESUB', ESUB.shape, ESUB.float().norm(dim=1)[:5], 'VOC', VOC[:10])
for u, r in pairs:
    p = tok.apply_chat_template([{'role':'user','content':u}], tokenize=False, add_generation_prompt=True)
    pi = tok(p, add_special_tokens=False).input_ids; ri = tok(r + tok.eos_token, add_special_tokens=False).input_ids
    ids = torch.tensor([pi + ri]).cuda(); lab = torch.tensor([[-100]*len(pi) + ri]).cuda()
    with torch.no_grad():
        hs = m.model(input_ids=ids).last_hidden_state
        lg = hs[:, :-1].float() @ ESUB.float().T; tg = lab[:, 1:]
        tm = torch.where(tg >= 0, MAP[tg.clamp(min=0)], torch.full_like(tg, -100))
        l1 = torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), tm.reshape(-1), ignore_index=-100)
        l0 = m(input_ids=ids, labels=lab).loss
    print(round(l1.item(),4), round(l0.item(),4), 'eos', tok.eos_token, ri[-3:], tm[0, -4:].tolist())

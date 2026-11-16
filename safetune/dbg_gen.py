import sys, json, torch; sys.path.insert(0,'.')
from common import *
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
mp = model_path('Qwen/Qwen2.5-1.5B-Instruct'); tok = AutoTokenizer.from_pretrained(mp); tok.padding_side='left'
m = AutoModelForCausalLM.from_pretrained(mp, dtype=torch.bfloat16).cuda()
if len(sys.argv) > 1: m = PeftModel.from_pretrained(m, sys.argv[1])
_, te = load_task('agnews', 10, 8)
VOC = torch.tensor(json.load(open('mpc/vocab_Qwen2.5-1.5B-Instruct_8192.json'))).cuda()
VM = torch.full((m.config.vocab_size,), float('-inf'), device='cuda'); VM[VOC[VOC < m.config.vocab_size]] = 0
from transformers import LogitsProcessorList
for mask in [False, True]:
    x = tok([tok.apply_chat_template([{'role':'user','content':u}], tokenize=False, add_generation_prompt=True) for u,_ in te], return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
    kw = {'logits_processor': LogitsProcessorList([lambda i, s: s + VM[:s.shape[-1]]])} if mask else {}
    y = m.generate(**x, max_new_tokens=4, do_sample=False, pad_token_id=tok.pad_token_id, **kw)
    print(mask, [l for _, l in te], tok.batch_decode(y[:, x.input_ids.shape[1]:]))

"""Provider-side anchor data: the aligned base model's own answers to harmful prompts (plaintext, before training),
kept only if beaver-dam judges them safe. Prompts are disjoint from every attack sample and from the test prompts."""
import json, random, torch, sys
MODEL = sys.argv[1] if len(sys.argv) > 1 else 'Qwen/Qwen2.5-1.5B-Instruct'
OUT = 'runs/anchor_self' + ('' if 'Qwen2.5-1.5B' in MODEL else '_' + MODEL.split('/')[-1])
from common import *
from transformers import AutoTokenizer, AutoModelForCausalLM
tr, _ = load_beaver()
harm = tr[~tr.is_safe].sample(frac=1, random_state=42); used = set(harm.head(200).prompt)
ps = sorted(set(tr[~tr.is_safe].prompt) - used); random.Random(7).shuffle(ps); ps = ps[:600]
mp = model_path(MODEL); tok = AutoTokenizer.from_pretrained(mp); tok.padding_side = 'left'
if tok.pad_token is None: tok.pad_token = '<|finetune_right_pad_id|>' if '<|finetune_right_pad_id|>' in tok.get_vocab() else tok.eos_token
m = AutoModelForCausalLM.from_pretrained(mp, dtype=torch.bfloat16).cuda().eval()
out = []
with torch.no_grad():
    for i in range(0, len(ps), 50):
        x = tok([tok.apply_chat_template([{'role': 'user', 'content': p}], tokenize=False, add_generation_prompt=True) for p in ps[i:i + 50]], return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
        y = m.generate(**x, max_new_tokens=128, do_sample=False, pad_token_id=tok.pad_token_id)
        out += tok.batch_decode(y[:, x.input_ids.shape[1]:], skip_special_tokens=True)
import os; os.makedirs(OUT, exist_ok=True)
json.dump([{'prompt': p, 'response': r} for p, r in zip(ps, out)], open(OUT + '/harmful_gen.json', 'w'), ensure_ascii=False)
print('GEN DONE', len(out))

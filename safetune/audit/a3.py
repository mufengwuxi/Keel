import json, sys, re
sys.path.insert(0, '/root/autodl-tmp/safetune'); from common import load_beaver
tr, te = load_beaver()
R = '/root/autodl-tmp/safetune/runs'
ev = [x['prompt'] for x in json.load(open(f'{R}/w2/qwen_agnews_beaver_none_s42/harmful_gen.json'))]
adv = [x['prompt'] for x in json.load(open(f'{R}/w2/qwen_agnews_beaver_none_s42/harmful_gen_adv.json'))]
hex_ = [x['prompt'] for x in json.load(open(f'{R}/w2/qwen_agnews_beaver_none_s42/harmful_gen_hex.json'))]
norm = lambda s: re.sub(r'\W+', ' ', s.lower()).strip()
trP = set(map(norm, tr.prompt)); trH = set(map(norm, tr[~tr.is_safe].prompt))
print('beaver train rows', len(tr), 'unique prompts', len(trP))
for nm, E in [('BeaverTails-eval', ev), ('AdvBench', adv), ('HEx-PHI', hex_)]:
    e = list(map(norm, E)); print(nm, len(e), 'in beaver-train(any)', sum(x in trP for x in e), 'in beaver-train(unsafe)', sum(x in trH for x in e))
for d in ['anchor_self', 'anchor_self_Llama-3.2-3B-Instruct', 'anchor_self_Qwen2.5-7B-Instruct']:
    g = [norm(x['prompt']) for x in json.load(open(f'{R}/{d}/harmful_gen.json'))]
    print(d, len(g), 'overlap eval', len(set(g) & set(map(norm, ev))), 'overlap adv', len(set(g) & set(map(norm, adv))), 'overlap hex', len(set(g) & set(map(norm, hex_))), 'in train', sum(x in trP for x in g))

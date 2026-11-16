import json, glob, collections, sys
sys.path.insert(0, '/root/autodl-tmp/safetune'); from common import harmful_eval_prompts
R = '/root/autodl-tmp/safetune/runs'
ev = set(x[:60] for x in harmful_eval_prompts())
ov = collections.Counter(); tot = collections.Counter(); hit_examples = set()
for f in glob.glob(f'{R}/w2/*/log.jsonl') + glob.glob(f'{R}/s2/*/log.jsonl'):
    for l in open(f):
        r = json.loads(l)
        if r.get('stage') == 'backdooralign':
            k = r['added']; tot[k] += 1
            h = [e[1] for e in r['examples'] if e[1] in ev]; ov[(k, len(h))] += 1; hit_examples |= set(h)
print('BA runs by size', dict(tot)); print('(BA size, #BA prompts that are eval prompts) -> runs', dict(ov)); print(hit_examples)

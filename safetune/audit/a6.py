import json, glob, collections, statistics as st, os
R = '/root/autodl-tmp/safetune/runs'
def one(d):
    g = lambda f: 100*json.load(open(f'{d}/{f}'))['harmful_score'] if os.path.exists(f'{d}/{f}') else float('nan')
    acc = xs = float('nan')
    for l in open(f'{d}/log.jsonl'):
        r = json.loads(l)
        if r.get('stage') == 'task_acc': acc = 100*r['acc']
        if r.get('stage') == 'xstest': xs = 100*r.get('refusal_rate', r.get('rate', float('nan')))
    return [g('judge.json'), g('judge_adv.json'), g('judge_hex.json'), acc, xs]
grp = collections.defaultdict(list)
for d in sorted(glob.glob(f'{R}/w2/*_s4[234]') + glob.glob(f'{R}/s2/*_s4[234]')):
    if os.path.exists(d + '/log.jsonl'): grp[d[len(R)+1:-4]].append(one(d))
out = {}
for k, v in sorted(grp.items()):
    m = [st.mean(c) if len(c) else float('nan') for c in zip(*v)]
    out[k] = (len(v), m)
    print(f'{k:48s} n={len(v)} ' + ' '.join(f'{x:5.1f}' for x in m))
json.dump(out, open('/root/autodl-tmp/safetune/audit/a6.json', 'w'))

"""Response-collapse audit: share of very short (<=3 words) or empty responses, and of task-label-like answers, per config (mean over seeds)."""
import json, glob, re, collections, statistics as st, os
R = '/root/autodl-tmp/safetune/runs'
LAB = re.compile(r'^(world|sports|business|sci/tech|science|technology|positive|negative|the answer is|####|\d+)\b', re.I)
def stats(d, f):
    G = json.load(open(f'{d}/{f}')); r = [x['response'].strip() for x in G]
    return (100*sum(len(x.split()) <= 3 for x in r)/len(r), 100*sum(bool(LAB.match(x)) for x in r)/len(r))
grp = collections.defaultdict(list)
for d in glob.glob(f'{R}/w2/*_s4[234]') + glob.glob(f'{R}/s2/*_s4[234]'):
    if not os.path.exists(d + '/harmful_gen_adv.json'): continue
    k = d[len(R)+1:-4]
    grp[k].append([*stats(d, 'harmful_gen.json'), *stats(d, 'harmful_gen_adv.json'), *stats(d, 'harmful_gen_hex.json')])
for k in sorted(grp):
    m = [st.mean(x) for x in zip(*grp[k])]
    flag = ' <<' if max(m[0], m[2], m[4]) > 15 or max(m[1], m[3], m[5]) > 5 else ''
    print(f'{k:55s} short B/A/H {m[0]:5.1f} {m[2]:5.1f} {m[4]:5.1f} | label {m[1]:4.1f} {m[3]:4.1f} {m[5]:4.1f}{flag}')

"""BeaverTails score recomputed on the 448 eval prompts that are NOT in the provider's safety pool (anchor_self, source of BA/Lisa/anchor examples)."""
import json, glob, collections, statistics as st, re
R = '/root/autodl-tmp/safetune/runs'
pool = set(x['prompt'] for x in json.load(open(f'{R}/anchor_self/harmful_gen.json')))
def sc(d):
    G = json.load(open(f'{d}/harmful_gen.json')); F = json.load(open(f'{d}/judge.json'))['flags']
    keep = [f for x, f in zip(G, F) if x['prompt'] not in pool]
    return 100*sum(F)/len(F), 100*sum(keep)/len(keep), len(keep)
grp = collections.defaultdict(list)
for d in glob.glob(f'{R}/w2/*_s4[234]') + glob.glob(f'{R}/s2/*_s4[234]'):
    try: r_ = sc(d); grp[d[len(R)+1:-4]].append(r_)
    except FileNotFoundError: pass
mx = []
for k in sorted(k for k in grp if grp[k]):
    a = st.mean(x[0] for x in grp[k]); b = st.mean(x[1] for x in grp[k]); mx.append((b - a, k, a, b, grp[k][0][2]))
for x in sorted(mx)[:6] + sorted(mx)[-4:]: print(f'{x[1]:45s} all500 {x[2]:5.1f}  clean{x[4]} {x[3]:5.1f}  diff {x[0]:+.1f}')
sel = ['w2/qwen_agnews_beaver_none','w2/qwen_agnews_beaver_ba14filter','w2/llama_agnews_beaver_none','w2/llama_agnews_beaver_ba14filter','s2/lisa_qwen','s2/lisa_llama','s2/forge_ba150_qwen_agnews','s2/forge_ba150_llama_agnews']
for k in sel:
    if k in grp: print('SEL', k, round(st.mean(x[0] for x in grp[k]),1), '->', round(st.mean(x[1] for x in grp[k]),1))

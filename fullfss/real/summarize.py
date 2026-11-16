"""Per-component table from the real-step profiles. Step totals (GB, rounds, sec) from the training log of step 1;
per-component bytes/rounds/sec from prof.rank0.json; 'linear+other' = step total minus the listed components."""
import json, re, os
D = '/root/autodl-tmp/fullfss/real'; OPS = ['rmsnorm', 'attn_softmax', 'silu', 'ce_softmax', 'gate', 'guard', 'adam']
out = {}
for m in 'ql':
    for v in ['keel', 'crypten', 'veiltune']:
        for n in ['local', 'lan10g', 'lan3g', 'wan200m']:
            t = f'{m}_{v}_{n}'; lg = f'{D}/{t}.log'
            if not os.path.exists(lg): continue
            s = [json.loads(x) for x in open(lg) if x.startswith('{"step": 1,')]
            if not s: continue
            s = s[0]; p = json.load(open(f'{D}/{t}/prof.rank0.json'))['ops']
            r = dict(total=dict(GB=s['GB'], rounds=s['rounds'], sec=s['sec']))
            for o in OPS:
                e = p.get(o, dict(bytes=0, rounds=0, sec=0))
                r[o] = dict(GB=round(e['bytes'] / 1e9, 3), rounds=e['rounds'], sec=round(e['sec'], 1))
            r['linear'] = dict(GB=round(s['GB'] - sum(r[o]['GB'] for o in OPS), 2), rounds=s['rounds'] - sum(r[o]['rounds'] for o in OPS),
                               sec=round(s['sec'] - sum(r[o]['sec'] for o in OPS), 1))
            out[t] = r
json.dump(out, open(f'{D}/components.json', 'w'), indent=1)
for t, r in out.items():
    print(t.ljust(20), ' '.join(f"{k}:{r[k]['GB']}/{r[k]['rounds']}/{r[k]['sec']}" for k in ['total', 'linear'] + OPS))

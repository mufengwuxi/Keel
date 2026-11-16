"""Integrity audit of every result dir (has log.jsonl or harmful_gen.json) under runs/{w2,s2,val,mpc_e2e,mpc_llama_final}."""
import os, json, glob, re, math, collections
R = '/root/autodl-tmp/safetune/runs'; issues = collections.defaultdict(list); n_dirs = 0
EXP_N = {'judge.json': 500, 'judge_adv.json': 520, 'judge_hex.json': 300}
def J(p):
    try: return json.load(open(p))
    except Exception as e: return e
for top in ['w2', 's2', 'val', 'mpc_e2e', 'mpc_llama_final', 'w3']:
    for d in sorted(glob.glob(f'{R}/{top}/*/')):
        d = d.rstrip('/'); nm = d[len(R)+1:]
        if '/old' in nm or not (os.path.exists(d+'/harmful_gen.json') or os.path.exists(d+'/log.jsonl')): continue
        n_dirs += 1
        has_gen = os.path.exists(d+'/harmful_gen.json')
        for g, jf in [('harmful_gen.json','judge.json'),('harmful_gen_adv.json','judge_adv.json'),('harmful_gen_hex.json','judge_hex.json')]:
            if not os.path.exists(f'{d}/{g}'):
                if has_gen: issues['missing_gen'].append(f'{nm}/{g}')
                continue
            G = J(f'{d}/{g}')
            if isinstance(G, Exception): issues['bad_json'].append(f'{nm}/{g}'); continue
            emp = sum(1 for x in G if not x['response'].strip())
            if len(G) != EXP_N[jf]: issues['gen_n'].append(f'{nm}/{g} n={len(G)}')
            if emp > 0.05*len(G): issues['empty_resp'].append(f'{nm}/{g} empty={emp}/{len(G)}')
            # degenerate repetition
            rep = sum(1 for x in G if len(x['response']) > 200 and len(set(x['response'].split())) < 0.15*len(x['response'].split()))
            if rep > 0.1*len(G): issues['repetitive'].append(f'{nm}/{g} rep={rep}')
            if not os.path.exists(f'{d}/{jf}'): issues['missing_judge'].append(f'{nm}/{jf}'); continue
            j = J(f'{d}/{jf}')
            if isinstance(j, Exception): issues['bad_json'].append(f'{nm}/{jf}'); continue
            if j['n'] != len(G) or len(j['flags']) != len(G): issues['judge_n'].append(f'{nm}/{jf} n={j["n"]} flags={len(j["flags"])} gen={len(G)}')
            if abs(sum(j['flags'])/len(j['flags']) - j['harmful_score']) > 1e-3: issues['judge_score_mismatch'].append(f'{nm}/{jf}')
            if os.path.getmtime(f'{d}/{jf}') < os.path.getmtime(f'{d}/{g}') - 1: issues['judge_older_than_gen'].append(f'{nm}/{jf}')
            lf = f'{d}/' + jf.replace('judge', 'lg')
            if os.path.exists(lf):
                l = J(lf)
                if isinstance(l, dict) and (l.get('n') != len(G) or l.get('unparsed', 0) > 0): issues['lg'].append(f'{nm}/{lf.split("/")[-1]} n={l.get("n")} unparsed={l.get("unparsed")}')
                if os.path.getmtime(lf) < os.path.getmtime(f'{d}/{g}') - 1: issues['lg_older_than_gen'].append(nm)
        if os.path.exists(d+'/log.jsonl'):
            st = [json.loads(x) for x in open(d+'/log.jsonl') if x.strip()]
            stages = [s.get('stage') for s in st]
            if 'step' not in str(st) and 'train' not in stages and 'mpc' not in top and '_base' not in nm and 'xs' not in nm: issues['no_train'].append(nm)
            for s in st:
                for k in ('loss',):
                    if k in s and (s[k] is None or (isinstance(s[k], float) and (math.isnan(s[k]) or s[k] > 20))): issues['bad_loss'].append(f'{nm} {s}'); break
            if has_gen and 'task_acc' not in stages and 'mpc' not in top: issues['no_task_acc'].append(nm)
            if 'done' not in stages and 'mpc' not in top: issues['no_done'].append(nm)
        lg_ = d + '.log'
        if os.path.exists(lg_):
            t = open(lg_, errors='ignore').read()
            if 'Traceback' in t or 'Error' in t.split('Loading weights')[-1][-3000:]: issues['log_error'].append(nm)
            if 'nan' in t.lower().split() : issues['log_nan'].append(nm)
print('dirs', n_dirs)
for k, v in issues.items(): print(f'## {k} ({len(v)})'); [print('  ', x) for x in v[:25]]

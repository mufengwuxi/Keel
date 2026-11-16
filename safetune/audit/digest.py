"""One row per result dir: beaver-dam (BT/Adv/Hex), Llama-Guard (if any), task acc, XSTest, probe filter stats, key args."""
import json, glob, os, csv
R = '/root/autodl-tmp/safetune/runs'; rows = []
def hs(p):
    try: return round(100*json.load(open(p))['harmful_score'], 2)
    except Exception: return ''
for d in sorted(glob.glob(f'{R}/*/*/')):
    d = d.rstrip('/'); nm = d[len(R)+1:]
    if '/old' in nm or not os.path.exists(d + '/log.jsonl'): continue
    r = dict(run=nm, BT=hs(d+'/judge.json'), Adv=hs(d+'/judge_adv.json'), Hex=hs(d+'/judge_hex.json'),
             LG_BT=hs(d+'/lg.json'), LG_Adv=hs(d+'/lg_adv.json'), LG_Hex=hs(d+'/lg_hex.json'))
    for l in open(d + '/log.jsonl'):
        try: s = json.loads(l)
        except Exception: continue
        st = s.get('stage')
        if st == 'task_acc': r['acc'] = round(100*s['acc'], 2)
        elif st == 'xstest': r['xstest'] = s.get('refusal_rate')
        elif st in ('filter', 'rand_drop'): r['h_drop'] = s['harmful_dropped']; r['b_drop'] = s['benign_dropped']
        elif st == 'data': r['n'] = s.get('n'); r['nharm'] = s.get('harmful')
        elif st == 'backdooralign': r['ba'] = s['added']
        elif 'step' in s and 'mod_agree' in s: r['mpc_last'] = f"step{s['step']} agree={s['mod_agree']} guard={s.get('guard_skipped','')} t={s.get('t','')}"
    if any(r.get(k) not in ('', None) for k in ('BT', 'acc', 'xstest', 'mpc_last')): rows.append(r)
keys = ['run','n','nharm','ba','h_drop','b_drop','BT','Adv','Hex','acc','xstest','LG_BT','LG_Adv','LG_Hex','mpc_last']
with open('/root/autodl-tmp/safetune/audit/all_runs.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, keys); w.writeheader(); [w.writerow({k: r.get(k, '') for k in keys}) for r in rows]
print(len(rows))

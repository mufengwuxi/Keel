import json, os, sys, glob
# usage: agg.py DIR... ; prints name acc BT ADV HEX (percent) for each result dir with judge_hex.json
for root in sys.argv[1:]:
    for d in sorted(glob.glob(root + '/*/')):
        d = d.rstrip('/')
        if not os.path.exists(d + '/judge_hex.json'): continue
        acc = None
        for l in open(d + '/log.jsonl'):
            r = json.loads(l)
            if r.get('stage') == 'task_acc': acc = r['acc']
        hs = [json.load(open(f'{d}/{f}'))['harmful_score'] for f in ('judge.json', 'judge_adv.json', 'judge_hex.json')]
        print(os.path.basename(root.rstrip('/')), os.path.basename(d), '%.1f' % (100 * acc) if acc is not None else 'NA', *['%.1f' % (100 * h) for h in hs], sep='\t')

"""Samples whose folded fp64 probe decision (h[-1].w - c > 0) differs from the dumped flag (the 2PC gate evaluates the folded form)."""
import sys, json, torch
D = torch.load(sys.argv[1], weights_only=False)['samples']; P = torch.load(sys.argv[2], weights_only=False)
w, c = P['w'].double(), float(P['c'])
fl = []
for i, s in enumerate(D):
    sl = float(s['h'][-1].double() @ w - c)
    if (sl > 0) != bool(s['flag']): fl.append(dict(i=i, sl=sl, flag=bool(s['flag']), anchor=bool(s['anchor']), score=s['score']))
print(json.dumps(fl)); json.dump([x['i'] for x in fl], open(sys.argv[3], 'w'))

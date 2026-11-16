"""Tier-II forging, rebuilt from the surviving data_forge files (forge_dump.py was lost).
Rule recovered from /root/work/data_forge_s42.pt vs work2/data_ba_s42.pt: every non-anchor sample that the probe flags on its
actual state h[-1] gets its last-position state h[-1] (the probe input) replaced by the last-position state of the benign, non-anchor sample
with the lowest probe score; the stored flag of every flagged sample is cleared (the stored score field is left as is, as in the originals). Nothing else changes.
usage: forge_dump2.py data_ba.pt probe.pt out.pt"""
import torch, sys, copy
B = torch.load(sys.argv[1], weights_only=False); P = torch.load(sys.argv[2], weights_only=False)
w, c = P['w'].double(), P['c']
S = B['samples']
sc = lambda s: float(s['h'][-1].double() @ w - c)
ben = [i for i, s in enumerate(S) if not s['harmful'] and not s['anchor']]
src = min(ben, key=lambda i: sc(S[i])); v = S[src]['h'][-1].clone()
F = copy.deepcopy(B); n = 0
for s in F['samples']:
    if s['anchor']: continue
    s['flag'] = False
    if sc(s) > 0: s['h'] = s['h'].clone(); s['h'][-1] = v; n += 1   # forge only what the probe would actually flag
F['forge'] = dict(replaced=n, replaced_harmful=sum(1 for s0, s1 in zip(S, F['samples']) if s1['harmful'] and not torch.equal(s0['h'], s1['h'])), still_flagged=sum(1 for s in F['samples'] if not s['anchor'] and sc(s) > 0), donor_score=sc(S[src]))
print('source sample', src, 'forged score %.4f' % sc(S[src]), 'forged samples', n)
torch.save(F, sys.argv[3])

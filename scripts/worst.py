"""Data file whose first (and only) step holds the 8 samples with the most rows x length (peak GPU memory of a step)."""
import torch, sys
d = torch.load(sys.argv[1], weights_only=False); S = d['samples']
key = lambda s: int((s['tg'] >= 0).sum()) * s['h'].shape[0] + s['h'].shape[0] ** 2
idx = sorted(range(len(S)), key=lambda i: -key(S[i]))[:8]
print('worst samples', [(i, S[i]['h'].shape[0], int((S[i]['tg'] >= 0).sum()), S[i]['anchor']) for i in idx])
torch.save(dict(samples=[S[i] for i in idx], args=d['args']), sys.argv[2])

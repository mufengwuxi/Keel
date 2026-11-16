"""cos / relative error between the LoRA updates (theta - init) of two runs. usage: cmp_theta2.py A.pt B.pt SEED D DKV"""
import torch, math, sys
def init_theta(nL, seed, D, DKV):
    g = torch.Generator().manual_seed(seed); b = 1 / math.sqrt(D)
    U = lambda *s: (torch.rand(*s, generator=g, dtype=torch.float64) * 2 - 1) * b
    return [(U(8, D), torch.zeros(D, 8, dtype=torch.float64), U(8, D), torch.zeros(DKV, 8, dtype=torch.float64)) for _ in range(nL)]
a = torch.load(sys.argv[1], weights_only=False)['theta']; b = torch.load(sys.argv[2], weights_only=False)['theta']
init = init_theta(len(a), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
for nm, J in [('A', [0, 2]), ('B', [1, 3])]:
    da = torch.cat([(L[j].double().cpu() - I[j]).flatten() for L, I in zip(a, init) for j in J]); db = torch.cat([(L[j].double().cpu() - I[j]).flatten() for L, I in zip(b, init) for j in J])
    print(nm, 'cos', round(float(da @ db / da.norm() / db.norm()), 5), 'rel', round(float((da - db).norm() / db.norm()), 4), 'upd norm', round(float(db.norm()), 4))

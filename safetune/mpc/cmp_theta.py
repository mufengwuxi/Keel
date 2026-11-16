import torch, math, sys
def init_theta(nL, seed):
    g = torch.Generator().manual_seed(seed); b = 1 / math.sqrt(1536)
    U = lambda *s: (torch.rand(*s, generator=g, dtype=torch.float64) * 2 - 1) * b
    return [(U(8, 1536), torch.zeros(1536, 8, dtype=torch.float64), U(8, 1536), torch.zeros(256, 8, dtype=torch.float64)) for _ in range(nL)]
init = init_theta(4, 0)
a = torch.load(sys.argv[1], weights_only=False)['theta']; b = torch.load(sys.argv[2], weights_only=False)['theta']
for nm, J in [('A', [0, 2]), ('B', [1, 3])]:
    da = torch.cat([(L[j].double() - I[j]).flatten() for L, I in zip(a, init) for j in J]); db = torch.cat([(L[j].double() - I[j]).flatten() for L, I in zip(b, init) for j in J])
    print(nm, 'cos', round(float(da @ db / da.norm() / db.norm()), 5), 'rel', round(float((da - db).norm() / db.norm()), 4), 'upd norm', round(float(db.norm()), 4))

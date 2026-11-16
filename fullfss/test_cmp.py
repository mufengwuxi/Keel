import sys, os, torch, crypten, crypten.mpc as mpc, json
sys.path.insert(0, '/root/autodl-tmp/fullfss'); import fssfull2 as F
@mpc.run_multiprocess(world_size=2)
def main():
    crypten.init(); r = crypten.communicator.get().get_rank()
    F.init(r, int(os.environ.get('FSS_PORT', '42721')), 16)
    torch.manual_seed(0)
    v = torch.exp(torch.empty(200000, dtype=torch.float64).uniform_(-17, 17))       # 2^-24 .. 2^24
    v[:10] = torch.tensor([2.0 ** k for k in range(-4, 6)], dtype=torch.float64)    # exactly on thresholds
    X = crypten.cryptensor(v.cuda(), src=0)
    sh = X._tensor.share; raw = getattr(sh, '_tensor', sh)
    K = list(range(-24, 25)); thr = [round(2.0 ** k * 65536) for k in K]
    b0 = F.stats()['bytes']; g = F.cmp_lt(raw, thr, bin=int(os.environ.get("CMPBIN","48"))); b1 = F.stats()['bytes']
    from crypten.cuda import CUDALongTensor
    G = crypten.cryptensor(torch.zeros(len(K), v.numel(), dtype=torch.float64).cuda())
    G._tensor.share = CUDALongTensor(g) if isinstance(sh, CUDALongTensor) else g
    gp = G.get_plain_text().double().cpu()
    venc = torch.round(v * 65536)
    ref = torch.stack([(venc < t).double() for t in thr])
    bad = (gp - ref).abs() > 1e-6
    Xp = X.get_plain_text().double().cpu(); xenc = torch.round(Xp * 65536)
    ref2 = torch.stack([(xenc < t).double() for t in thr]); bad2 = (gp - ref2).abs() > 1e-6
    js = bad.nonzero()[:, 0]
    if r == 0: print('by_j', torch.bincount(js, minlength=len(K)).tolist(), 'vs_shared_encoding_wrong', int(bad2.sum()))
    if r == 0: print(json.dumps(dict(N=v.numel(), J=len(K), wrong=int(bad.sum()), wrong_frac=float(bad.double().mean()), GB=round((b1 - b0) / 1e9, 4), example_wrong=[(int(i), int(j)) for i, j in bad.nonzero()[:5].tolist()])))
main()

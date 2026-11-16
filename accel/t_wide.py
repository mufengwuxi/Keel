import sys, os, time, torch, crypten, crypten.mpc as mpc, json
sys.path.insert(0,'/root/autodl-tmp/accel')
@mpc.run_multiprocess(world_size=2)
def main():
    crypten.init(); r = crypten.communicator.get().get_rank()
    import fssfull4 as F
    F.init(r, int(os.environ['FSS_PORT']), 16)
    torch.manual_seed(1)
    for R, V in [(13, 151936), (13, 128256), (3, 1000)]:
        x = torch.randn(R, V, dtype=torch.float64) * 3; x[:, 7] += 12      # one clear peak per row
        X = crypten.cryptensor(x.cuda()); x12 = X * (1.0 / 16); sh = x12._tensor.share; raw = getattr(sh, '_tensor', sh)
        from crypten.cuda import CUDALongTensor
        for name, fn in [('old', lambda: F.nexp(raw, 24)), ('wide', lambda: F.nexp_wide(raw, 24))]:
            fn(); torch.cuda.synchronize(); b0 = F.stats(); t0 = time.time(); ev = fn(); torch.cuda.synchronize(); t1 = time.time(); b1 = F.stats()
            E = X.clone(); E._tensor.share = CUDALongTensor(ev) if isinstance(sh, CUDALongTensor) else ev
            e = E.get_plain_text().double().cpu()
            ref = torch.exp(x - x.max(-1, keepdim=True).values)
            err = (e - ref).abs().max().item()
            if r == 0: print(json.dumps(dict(R=R, V=V, impl=name, MB=round((b1['bytes'] - b0['bytes']) / 1e6, 1), rounds=b1['rounds'] - b0['rounds'], ms=round(1e3 * (t1 - t0)), maxabs_err=err, rowsum_rel=float(((e.sum(-1) - ref.sum(-1)).abs() / ref.sum(-1)).max()))), flush=True)
main()

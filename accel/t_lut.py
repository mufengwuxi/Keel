import sys, os, time, torch, crypten, crypten.mpc as mpc, json
sys.path.insert(0,'/root/autodl-tmp/safetune/mpc'); sys.path.insert(0,'/root/autodl-tmp/zo-lora'); sys.path.insert(0,'/root/autodl-tmp/accel/mpc')
@mpc.run_multiprocess(world_size=2)
def main():
    crypten.init(); r = crypten.communicator.get().get_rank()
    import gpu_crypten_v2 as V; V.ARITH = crypten.mpc.ptype.arithmetic
    import qwen_crypten as QC
    assert QC.__file__.startswith('/root/autodl-tmp/accel')
    F = QC.fss_ready(); OPS = QC.OPS
    def snap():
        torch.cuda.synchronize(); s = crypten.communicator.get().get_communication_stats(); f = F.stats()
        return s['bytes'] + f['bytes'], s['rounds'] + f['rounds'], time.time()
    def meas(name, fn, ref, x):
        fn(); a = snap(); out = fn(); b = snap()
        y = out.get_plain_text().double().cpu(); rf = ref(x)
        rel = ((y - rf).abs() / rf.abs())
        if r == 0: print(json.dumps(dict(op=name, MB=round((b[0]-a[0])/1e6,3), rounds=b[1]-a[1], ms=round(1e3*(b[2]-a[2]),1), rel_max=float(rel.max()), rel_mean=float(rel.mean()), rel_p999=float(rel.quantile(0.999)))), flush=True)
    torch.manual_seed(0)
    for lo, hi, n in [(-6, 10, 4096), (-13, 23, 200000)]:
        x = torch.pow(2.0, torch.empty(n, 1, dtype=torch.float64).uniform_(lo, hi))
        X = crypten.cryptensor(x.cuda()); xr = X.get_plain_text().double().cpu()
        meas(f'rsqrt [{lo},{hi}] n={n}', lambda: OPS.rsqrt_newton(X), lambda z: z.rsqrt(), xr)
    for tmax in [128, 151936]:
        x = torch.empty(4096, 1, dtype=torch.float64).uniform_(1, tmax)
        X = crypten.cryptensor(x.cuda()); xr = X.get_plain_text().double().cpu()
        meas(f'recip tmax={tmax}', lambda: OPS.recip_den(X, tmax), lambda z: 1 / z, xr)
main()

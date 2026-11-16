import sys, os, time, torch, crypten, crypten.mpc as mpc, json
os.environ.setdefault('FSS','1'); os.environ.setdefault('FSS_EXP','1'); os.environ.setdefault('FSS_CMP','1')
os.environ.setdefault('FSS_LIB','/root/autodl-tmp/fullfss/src/libfss_full3_sm120.so')
sys.path.insert(0,'/root/autodl-tmp/safetune/mpc'); sys.path.insert(0,'/root/autodl-tmp/zo-lora'); sys.path.insert(0,'/root/autodl-tmp/fullfss/mpc')
@mpc.run_multiprocess(world_size=2)
def main():
    crypten.init(); r = crypten.communicator.get().get_rank()
    import qwen_crypten as QC, gpu_crypten_v2 as V
    F = QC.fss_ready(); OPS = QC.OPS
    def snap():
        torch.cuda.synchronize(); s = crypten.communicator.get().get_communication_stats(); f = F.stats()
        return s['bytes'] + f['bytes'], s['rounds'] + f['rounds'], time.time()
    def meas(name, fn):
        fn(); a = snap(); out = fn(); b = snap()
        if r == 0: print(json.dumps(dict(op=name, MB=round((b[0]-a[0])/1e6,2), rounds=b[1]-a[1], ms=round(1e3*(b[2]-a[2]),1))), flush=True)
        return out
    T = 128; D = 1536
    torch.manual_seed(0)
    v = crypten.cryptensor((torch.rand(T,1,dtype=torch.float64)*4+0.01).cuda())
    x = crypten.cryptensor(torch.randn(T,D,dtype=torch.float64).cuda())
    meas('cmp_lt_batch J=33 (rsqrt ladder)', lambda: V.cmp_lt_batch(v, [2.0**k for k in V.RS_K]))
    meas('rsqrt_newton [T,1]', lambda: OPS.rsqrt_newton(v))
    meas('mul x*x [T,D]', lambda: x*x)
    meas('mul x*r [T,D]x[T,1]', lambda: x*v)
    s = crypten.cryptensor((torch.randn(12,T,T,dtype=torch.float64)*3).cuda())
    den = crypten.cryptensor((torch.rand(12,T,1,dtype=torch.float64)*T+1).cuda())
    meas('recip_den [12,T,1] tmax=T', lambda: OPS.recip_den(den, T))
    meas('nexp [12,T,T]', lambda: QC.SecureQwen.softmax.__wrapped__ if False else None)
    mask = crypten.cryptensor(torch.ones(12,T,T,dtype=torch.float64).cuda()) if False else None
    Q = object.__new__(QC.SecureQwen)
    meas('softmax(no mask) [12,T,T]', lambda: Q.softmax(s))
    sv = crypten.cryptensor((torch.randn(T,16384,dtype=torch.float64)*3).cuda())
    meas('softmax [T,16384] (one CE chunk)', lambda: Q.softmax(sv))
    denv = crypten.cryptensor((torch.rand(T,1,dtype=torch.float64)*1000+1).cuda())
    meas('recip_den [T,1] tmax=151936', lambda: OPS.recip_den(denv, 151936))
crypten.cfg.mpc.provider = 'TTP'; crypten.cfg.communicator.verbose = True
main()

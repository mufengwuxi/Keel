import sys, os, time, torch, crypten, crypten.mpc as mpc, json
sys.path.insert(0,'/root/autodl-tmp/safetune/mpc'); sys.path.insert(0,'/root/autodl-tmp/zo-lora'); sys.path.insert(0,'/root/autodl-tmp/fullfss/mpc')
@mpc.run_multiprocess(world_size=2)
def main():
    crypten.init(); r = crypten.communicator.get().get_rank()
    import qwen_crypten as QC, gpu_crypten_v2 as V
    F = QC.fss_ready(); OPS = QC.OPS
    def snap():
        torch.cuda.synchronize(); s = crypten.communicator.get().get_communication_stats(); f = F.stats()
        return s['bytes'], s['rounds'], f['bytes'], f['rounds'], time.time()
    def meas(name, fn):
        fn(); a = snap(); out = fn(); b = snap()
        if r == 0: print(json.dumps(dict(op=name, crypMB=round((b[0]-a[0])/1e6,1), crypR=b[1]-a[1], fssMB=round((b[2]-a[2])/1e6,1), fssR=b[3]-a[3], ms=round(1e3*(b[4]-a[4]),1))), flush=True)
        return out
    R, Vv = 13, 151936
    torch.manual_seed(0)
    s = crypten.cryptensor((torch.randn(R,Vv,dtype=torch.float64)*3).cuda())
    Q = object.__new__(QC.SecureQwen)
    meas('CE softmax full', lambda: Q.softmax(s))
    s12 = s * (1.0/16); sh = s12._tensor.share; raw = getattr(sh,'_tensor',sh)
    meas('nexp only [13,151936] (padded to 2^18)', lambda: F.nexp(raw, 24))
    raw2 = raw[:, :131072].contiguous()
    meas('nexp only [13,131072]', lambda: F.nexp(raw2, 24))
    raw3 = raw.reshape(-1, 1187*0+128) if False else raw[:, :151936].reshape(13*1187, 128).contiguous()
    meas('nexp only [13*1187,128] (no pad)', lambda: F.nexp(raw3, 24))
    e = s.clone()
    den = crypten.cryptensor((torch.rand(R,1,dtype=torch.float64)*1000+1).cuda())
    meas('recip_den', lambda: OPS.recip_den(den, Vv))
    meas('e*recip mult [13,151936]', lambda: e * den)
    meas('cmp J=1 on [13,151936]', lambda: V.cmp_lt_batch(s, [0.0]))
crypten.cfg.mpc.provider = 'TTP'; crypten.cfg.communicator.verbose = True
main()

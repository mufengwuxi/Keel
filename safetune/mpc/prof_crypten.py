"""Per-operator communication breakdown of one 2PC forward+backward on the first saved sample."""
import sys, json, time, torch, os
sys.path.insert(0, '/root/autodl-tmp/safetune/mpc'); sys.path.insert(0, '/root/autodl-tmp/zo-lora')
import crypten, crypten.mpc as mpc
REF = sys.argv[1]
@mpc.run_multiprocess(world_size=2)
def worker():
    crypten.init(); import gpu_crypten_v2 as V_; V_.ARITH = crypten.mpc.ptype.arithmetic
    import qwen_crypten as QC
    comm = crypten.communicator.get(); rank = comm.get_rank(); acc = {}
    def wrap(obj, name, key):
        f = getattr(obj, name)
        def g(*a, **k):
            s0 = comm.get_communication_stats(); b0, r0 = s0['bytes'], s0['rounds']
            out = f(*a, **k); s1 = comm.get_communication_stats()
            e = acc.setdefault(key, [0, 0, 0]); e[0] += s1['bytes'] - b0; e[1] += s1['rounds'] - r0; e[2] += 1
            return out
        setattr(obj, name, g)
    wrap(QC.SecureQwen, 'silu_save', 'silu'); wrap(QC.SecureQwen, 'softmax', 'softmax'); wrap(QC.SecureQwen, 'rms', 'rms')
    wrap(QC.V, '_gate', 'cmp_inside'); 
    d = torch.load(REF, weights_only=False); DEV = 'cuda'
    sq = QC.SecureQwen(d, DEV)
    th = [tuple(crypten.cryptensor(t.to(DEV), src=1) for t in L_) for L_ in d['theta']]
    s = d['data'][0]; h, tg = s['h'], s['tg']; sel = (tg >= 0).nonzero().flatten()
    oh = torch.nn.functional.one_hot(tg[sel], d['nvoc']).double()
    hc, oc = crypten.cryptensor(h.to(DEV), src=0), crypten.cryptensor(oh.to(DEV), src=0)
    comm.reset_communication_stats(); t0 = time.time()
    sq.grads(hc, oc, sel.to(DEV), th, ls=64.0); torch.cuda.synchronize()
    st = comm.get_communication_stats()
    if rank == 0:
        print('TOTAL', round(st['bytes'] / 1e9, 3), 'GB', st['rounds'], 'rounds', round(time.time() - t0, 1), 's', flush=True)
        for k, (b, r, n) in acc.items(): print(k, round(b / 1e9, 3), 'GB', r, 'rounds', n, 'calls', flush=True)
if __name__ == '__main__':
    crypten.cfg.mpc.provider = 'TTP'; crypten.cfg.communicator.verbose = True
    worker()

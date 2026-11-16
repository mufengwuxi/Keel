"""Per-component cost of one 2PC training step of Qwen2.5-1.5B (batch of 8 samples, T=128 tokens, top 4 layers, LoRA r=8),
measured with the same operator code as mpc_train.py. The implementation is chosen by environment variables read by
qwen_crypten at import time:  Keel = FSS=1 FSS_EXP=1 FSS_CMP=1;  CrypTen built-ins = NATIVE_ALL=1;  VeilTune ops = none.
For every component: one warm-up call, then REPS measured calls; records communication (CrypTen + FSS channel, sent +
received, as in mpc_train.py), rounds, wall time, and the max error against the plaintext function.
Run under stage2/t37_netem.py for network emulation.   usage: python bench_ops.py OUT.json"""
import sys, os, json, math, time, torch
sys.path.insert(0, '/root/autodl-tmp/safetune/mpc'); sys.path.insert(0, '/root/autodl-tmp/zo-lora'); sys.path.insert(0, '/root/autodl-tmp/fullfss/mpc')
OUT = sys.argv[1]; REPS = int(os.environ.get('REPS', '1')); ONLY = os.environ.get('ONLY', '')
T, D, FF, NH, VOC = 128, 1536, 8960, 12, 8192
NPAR = 4 * (8 * D + D * 8 + 8 * D + 256 * 8)          # LoRA parameters of the 4 trained layers (r = 8)

def main():
    import crypten, crypten.mpc as mpc
    @mpc.run_multiprocess(world_size=2)
    def worker():
        crypten.init(); import gpu_crypten_v2 as V_; V_.ARITH = crypten.mpc.ptype.arithmetic
        import qwen_crypten as QC
        comm = crypten.communicator.get(); rank = comm.get_rank(); dev = 'cuda'
        g = torch.Generator().manual_seed(1)
        sq = object.__new__(QC.SecureQwen); sq.dev = dev; sq.D = D; sq.eps = QC.const(1e-6)
        oc = json.load(open('/root/autodl-tmp/safetune/mpc/outliers_Qwen2.5-1.5B-Instruct.json'))
        k = torch.zeros(D, dtype=torch.long)
        for ch, mx in zip(oc['channels'], oc['max']): k[ch] = max(0, math.ceil(math.log2(2 * mx / 32)))
        sq.cs = (2.0 ** (-k.double())).to(dev); sq.cinv = (4 ** k).to(dev)
        fss = QC.FSS or QC.FSS_EXP or QC.FSS_CMP
        def stats():
            torch.cuda.synchronize(); s = dict(comm.get_communication_stats())
            if fss:
                f = QC.fss_ready().stats(); s['bytes'] += f['bytes']; s['rounds'] += f.get('rounds', 0)
            return s
        mask = torch.ones(T, T, dtype=torch.float64, device=dev).tril()
        def R(*s, lo=-1.0, hi=1.0): return (torch.rand(*s, generator=g, dtype=torch.float64) * (hi - lo) + lo).to(dev)
        x_rms = R(T, D, lo=-3, hi=3); x_rms[:, (k > 0).to(dev)] *= 400.0      # residual stream with outlier channels
        sig = lambda z: 1 / (1 + torch.exp(-z))
        comps = {
            # name: (calls per training step, plaintext input, secure fn, plaintext reference)
            'rmsnorm':      (8 * 9, x_rms, lambda X: sq.rms(X, X[0] * 0 + 1)[0], lambda x: x / torch.sqrt((x * x).mean(-1, keepdim=True) + 1e-6)),
            'silu_fwd_bwd': (8 * 4, R(T, FF, lo=-12, hi=12), lambda X: crypten.stack(list(sq.silu_save(X))), lambda z: torch.stack([z * sig(z), sig(z) * (1 + z * (1 - sig(z)))])),
            'softmax_attn': (8 * 4, R(NH, T, T, lo=-8, hi=8), lambda X: sq.softmax(X, mask), lambda s: torch.softmax(s + (mask - 1) * 30, -1) * mask),
            'softmax_ce':   (8 * 1, R(T, VOC, lo=-20, hi=20), lambda X: sq.softmax(X), lambda s: torch.softmax(s, -1)),
            'gate_cmp':     (8 * 1, R(1, lo=-30, hi=30), lambda X: V_.cmp_lt_batch(X, [0.0])[0], lambda s: (s < 0).double()),
            'guard_cmp':    (8 * 1, R(NPAR, lo=-0.05, hi=0.05), lambda X: V_.cmp_lt_batch(X, [-1e4, 1e4]), lambda x: torch.stack([(x < -1e4).double(), (x < 1e4).double()])),
            'adam_rsqrt':   (1, 10.0 ** R(NPAR, lo=-2, hi=6), lambda X: QC.OPS.rsqrt_newton(X + 1e-10), lambda v: 1 / torch.sqrt(v + 1e-10)),
            'adam_clamp':   (1, R(NPAR, lo=-12, hi=12), lambda X: V_.cmp_lt_batch(X, [-10.0, 10.0]), lambda x: torch.stack([(x < -10).double(), (x < 10).double()])),
        }
        res = {}
        for name, (cnt, xin, f, ref) in comps.items():
            if ONLY and name not in ONLY.split(','): continue
            X = crypten.cryptensor(xin, src=0)
            try:
                y = f(X)                                                  # warm-up
                s0 = stats(); t0 = time.time()
                for _ in range(REPS): y = f(X)
                s1 = stats(); dt = (time.time() - t0) / REPS
                yp = y.get_plain_text().double(); r = ref(xin).to(yp.device).double()
                err = float((yp - r).abs().max())
                rel = float(((yp - r).abs() / (r.abs() + 1e-3)).max())
                res[name] = dict(per_call_GB=(s1['bytes'] - s0['bytes']) / REPS / 1e9, per_call_rounds=(s1['rounds'] - s0['rounds']) / REPS,
                                 per_call_s=dt, calls_per_step=cnt, max_abs_err=err, max_rel_err=rel, shape=list(xin.shape))
            except Exception as e:
                import traceback; res[name] = dict(error=repr(e)[:300], tb=traceback.format_exc()[-600:])
            if rank == 0:
                print('BENCH', name, json.dumps(res[name]), flush=True); json.dump(res, open(OUT, 'w'), indent=1)
        return None
    crypten.cfg.mpc.provider = 'TTP'; crypten.cfg.communicator.verbose = True
    worker()

if __name__ == '__main__':
    main()

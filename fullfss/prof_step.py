"""Communication breakdown of one 2PC training step by operator (profiling only; wraps the existing operators and
records CrypTen comm-stat and FSS-stat deltas around each call; nested calls are attributed to the outermost wrapper).
usage: python prof_step.py OUT.json mpc_train.py args..."""
import sys, os, json, runpy, atexit, time
sys.path.insert(0, '/root/autodl-tmp/safetune/mpc'); sys.path.insert(0, '/root/autodl-tmp/zo-lora')
import crypten, qwen_crypten as QC, gpu_crypten_v2 as V, gpu_crypten_lp as LP, gpu_crypten_bp2 as BP2
OUT = sys.argv[1]; ACC = {}; DEPTH = [0]; LAST = [0.0]
def snap():
    s = dict(crypten.communicator.get().get_communication_stats())
    b = s['bytes'] + (QC.fss_ready().stats()['bytes'] if QC.FSS else 0)
    return b, s['rounds']
def wrap(name, f):
    def g(*a, **k):
        if DEPTH[0]: return f(*a, **k)
        DEPTH[0] += 1; b0, r0 = snap()
        try: return f(*a, **k)
        finally:
            b1, r1 = snap(); DEPTH[0] -= 1
            e = ACC.setdefault(name, [0, 0, 0]); e[0] += b1 - b0; e[1] += r1 - r0; e[2] += 1
            if time.time() - LAST[0] > 5: LAST[0] = time.time(); dump()
    return g
V.SecureOpsV2.rsqrt_newton = wrap('rsqrt', V.SecureOpsV2.rsqrt_newton)
V.SecureOpsV2.recip_den = wrap('recip', V.SecureOpsV2.recip_den)
LP.SecureOpsLP.max_tree = staticmethod(wrap('max', LP.SecureOpsLP.max_tree))
BP2.SecureOpsBP2.max_tree = staticmethod(wrap('max', BP2.SecureOpsBP2.max_tree))
BP2.SecureOpsBP2.exp_free = staticmethod(wrap('exp', BP2.SecureOpsBP2.exp_free))
LP.ltz_lowprec = wrap('cmp_lowprec', LP.ltz_lowprec)
QC._gate = wrap('cmp_gate', QC._gate)
QC.SecureQwen.silu_save = wrap('silu', QC.SecureQwen.silu_save)
QC.SecureQwen.grads = wrap('ALL_grads', QC.SecureQwen.grads) if False else QC.SecureQwen.grads
def dump():
    try: r = crypten.communicator.get().get_rank()
    except Exception: r = 'x'
    b, rd = snap()
    json.dump(dict(ops=ACC, total_bytes=b, total_rounds=rd), open(f'{OUT}.rank{r}.json', 'w'), indent=1)
atexit.register(dump)
sys.argv = sys.argv[2:]
runpy.run_path(sys.argv[0], run_name='__main__')

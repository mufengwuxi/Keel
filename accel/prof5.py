"""Per-component profile of one real 2PC training step (profiling only; the protocol is unchanged).
Wraps the component entry points and records, per component, the CrypTen + Sigma-channel bytes, rounds and the
GPU-synchronised wall time between entry and exit (under t37_netem the emulated network delay is slept inside the
communication calls, so it is included). Nested calls are attributed to the outermost wrapper.
Components: rmsnorm (forward RMSNorm incl. rsqrt), attn_softmax, ce_softmax (|V|-way softmax of the head), silu
(SiLU and SiLU'), gate (probe comparison), guard (per-sample range check), adam (rsqrt + clamp); the rest of the step
(linear layers, Beaver products, LoRA, backward matmuls, sharing of inputs) is the step total from the training log
minus their sum.  usage: python t37_netem.py prof3.py OUT mpc_train.py args...   -> OUT.rank{0,1}.json"""
import sys, os, json, runpy, time, torch
sys.path.insert(0, '/root/autodl-tmp/safetune/mpc'); sys.path.insert(0, '/root/autodl-tmp/zo-lora'); sys.path.insert(0, '/root/autodl-tmp/accel/mpc')
import crypten, qwen_crypten as QC, gpu_crypten_v2 as V
assert QC.__file__.startswith('/root/autodl-tmp/accel/mpc'), QC.__file__
OUT = sys.argv[1]; ACC = {}; DEPTH = [0]; PHASE = ['sample']; LAST = [0.0]
def snap():
    s = dict(crypten.communicator.get().get_communication_stats())
    b, r = s['bytes'], s['rounds']
    if QC.FSS:
        f = QC.fss_ready().stats(); b += f['bytes']; r += f.get('rounds', 0)
    return b, r
def dump():
    r = crypten.communicator.get().get_rank(); b, rd = snap()
    json.dump(dict(ops={k: dict(bytes=v[0], rounds=v[1], sec=round(v[2], 3), calls=v[3]) for k, v in ACC.items()},
                   bytes_now=b, rounds_now=rd, t=time.time()), open(f'{OUT}.rank{r}.json', 'w'), indent=1)
def wrap(name, f, label=None):
    def g(*a, **k):
        if DEPTH[0]: return f(*a, **k)
        nm = label(a, k) if label else name
        DEPTH[0] += 1; torch.cuda.synchronize(); b0, r0 = snap(); t0 = time.time()
        try: return f(*a, **k)
        finally:
            torch.cuda.synchronize(); t1 = time.time(); b1, r1 = snap(); DEPTH[0] -= 1
            e = ACC.setdefault(nm, [0, 0, 0.0, 0]); e[0] += b1 - b0; e[1] += r1 - r0; e[2] += t1 - t0; e[3] += 1
            if nm == 'adam' or t1 - LAST[0] > 5: LAST[0] = t1; dump()
    return g
S = QC.SecureQwen
S.rms = wrap('rmsnorm', S.rms)
S.silu_save = wrap('silu', S.silu_save)
S.softmax = wrap('softmax', S.softmax, label=lambda a, k: 'attn_softmax' if (len(a) > 2 and a[2] is not None) or k.get('mask') is not None else 'ce_softmax')
_g = S.grads
def grads(*a, **k):
    PHASE[0] = 'sample'; return _g(*a, **k)
S.grads = grads
QC._gate = wrap('gate', QC._gate)
def rs_label(a, k):
    PHASE[0] = 'adam'; return 'adam'
V.SecureOpsV2.rsqrt_newton = wrap('adam', V.SecureOpsV2.rsqrt_newton, label=rs_label)   # reaches depth 0 only in Adam
V.cmp_lt_batch = wrap('cmp', V.cmp_lt_batch, label=lambda a, k: 'guard' if PHASE[0] == 'sample' else 'adam')
M = crypten.mpc.MPCTensor
def _lab(kind):
    def f(a, k):
        x, y = a[0], a[1] if len(a) > 1 else None
        sec = isinstance(y, M)
        return f'{kind}_{"ss" if sec else "sp"}'
    return f
for nm in ('mul', '__mul__', 'matmul'):
    if hasattr(M, nm): setattr(M, nm, wrap(nm, getattr(M, nm), label=_lab('matmul' if nm == 'matmul' else 'mul')))
S._logits = wrap('logits', S._logits); S._back_E = wrap('backE', S._back_E)
sys.argv = sys.argv[2:]
runpy.run_path(sys.argv[0], run_name='__main__')

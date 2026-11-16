"""End-to-end LoRA fine-tuning of the Qwen2.5 tail under 2PC (CrypTen, TTP dealer), and its plaintext FP64 twin.

Per step: every sample's tail forward/backward runs on secret shares (SecureQwen.grads); the provider's moderation
probe s = h_last.w - c is evaluated on the shared state and its gate multiplies the sample's loss gradient (no one
learns which samples were dropped); the provider's anchor samples enter like user samples; the summed gradient is
normalised by the public target-token count of the batch; Adam runs on shares (scaled domain G = S*g, bias
corrections in public lr_t/eps_t, rsqrt by the VeilTune octave ladder); the LoRA master copy is kept at TS x scale
for update precision. Lengths and target positions are public (as in the plaintext packing).
--mode plain runs the identical algorithm in FP64 with plaintext probe decisions (the reference)."""
import sys, os, json, math, time, argparse, torch
ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True); ap.add_argument('--tail', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--mode', choices=['plain', 'mpc'], default='plain')
ap.add_argument('--bs', type=int, default=8); ap.add_argument('--lr', type=float, default=3e-4); ap.add_argument('--warmup', type=int, default=20)
ap.add_argument('--only_step', type=int, default=0, help='cost measurement only: run just the batch of this (1-indexed) step of the schedule, from the initial adapter'); ap.add_argument('--steps', type=int, default=0); ap.add_argument('--epochs', type=int, default=1); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--filter', action='store_true'); ap.add_argument('--probe', default='')
ap.add_argument('--share_tau', action='store_true', help='secret-share the probe threshold from the provider (rank 1) instead of using it as a public constant')
ap.add_argument('--ls', type=float, default=64.0); ap.add_argument('--S', type=float, default=1e4); ap.add_argument('--eps', type=float, default=1e-6)
ap.add_argument('--TS', type=float, default=64.0); ap.add_argument('--log_every', type=int, default=10); ap.add_argument('--rs_kmax', type=int, default=20); ap.add_argument('--diag', action='store_true'); ap.add_argument('--gbound', type=float, default=1e4); ap.add_argument('--qclip', type=float, default=10.0)
ap.add_argument('--flip', default='', help='plain mode only: json list of sample indices whose probe flag is flipped (to replay the 2PC gate decisions)')
ap.add_argument('--drop', default='', help="plain mode only: 'step:i,step:i' samples the 2PC guard dropped, replayed in the twin")
ap.add_argument('--skip_steps', default='', help="plain mode only: comma-separated steps skipped as a whole (VeilTune-style oblivious step skipping: adapter and both Adam moments keep their previous values)")
ap.add_argument('--stop_after', type=int, default=0, help='mpc mode: leave after this many steps, each party saving its own shares (process restart bounds a GPU memory leak of the FSS path)')
ap.add_argument('--resume', action='store_true', help='mpc mode: continue from the shares saved by --stop_after')
a = ap.parse_args()
os.environ['RS_KMAX'] = str(a.rs_kmax)
sys.path.insert(0, '/root/autodl-tmp/safetune/mpc'); sys.path.insert(0, '/root/autodl-tmp/zo-lora'); sys.path.insert(0, '/root/autodl-tmp/accel/mpc')  # accelerated copy (ACC_CE / ACC_LUT); full-FSS variant: qwen_crypten from fullfss/mpc
B1, B2 = 0.9, 0.999

def init_theta(nL, seed, D=1536, DKV=256):
    # same init as PEFT (kaiming-uniform A with bound 1/sqrt(D), zero B); D/DKV = hidden size and k/v width of the model
    g = torch.Generator().manual_seed(seed); b = 1 / math.sqrt(D)
    U = lambda *s: (torch.rand(*s, generator=g, dtype=torch.float64) * 2 - 1) * b
    return [(U(8, D), torch.zeros(D, 8, dtype=torch.float64), U(8, D), torch.zeros(DKV, 8, dtype=torch.float64)) for _ in range(nL)]

def plain_tail(d, dev):
    from qwen_tail import QwenTail
    t = QwenTail.__new__(QwenTail); c = d['cfg']
    t.W = [{k: v.to(dev) for k, v in W.items()} for W in d['W']]; t.nf, t.E = d['nf'].to(dev), d['E'].to(dev)
    t.D, t.NH, t.KV, t.HD, t.G, t.eps, t.theta_rope = c['D'], c['NH'], c['KV'], c['HD'], c['G'], c['eps'], c['theta_rope']
    if c.get('inv_freq') is not None: t.inv_freq, t.rope_scale = c['inv_freq'], c.get('rope_scale', 1.0)
    t.dtype, t.device = torch.float64, dev
    return t

def schedule(N):
    bl = []; g = torch.Generator().manual_seed(1000 + a.seed)
    for ep in range(a.epochs):                                  # public reshuffle per epoch (epoch 0 keeps the dump order)
        idx = list(range(N)) if ep == 0 else torch.randperm(N, generator=g).tolist()
        bl += [idx[i:i + a.bs] for i in range(0, N, a.bs)]
    return bl[:a.steps] if a.steps else bl

def lr_eps(step):   # step is 1-indexed; warmup as LambdaLR(min(1,(s+1)/W)) in the plaintext trainer
    lr = a.lr * min(1.0, step / a.warmup)
    return lr * math.sqrt(1 - B2 ** step) / (1 - B1 ** step), a.eps * math.sqrt(1 - B2 ** step)

def log(f, **k): print(json.dumps(k), flush=True); f.write(json.dumps(k) + '\n'); f.flush()

FLIP = set(json.load(open(a.flip))) if a.flip else set()
SKIP = set(int(x) for x in a.skip_steps.split(',')) if a.skip_steps else set()
DROP = set(tuple(int(x) for x in p.split(':')) for p in a.drop.split(',')) if a.drop else set()
def run_plain():
    dev = 'cuda'; D = torch.load(a.data, weights_only=False)['samples']; d = torch.load(a.tail, weights_only=False)
    t = plain_tail(d, dev); th = [[x.to(dev) for x in L_] for L_ in init_theta(len(d['W']), a.seed, d['cfg']['D'], d['cfg']['KV'] * d['cfg']['HD'])]
    m = [[torch.zeros_like(x) for x in L_] for L_ in th]; v = [[torch.zeros_like(x) for x in L_] for L_ in th]
    os.makedirs(a.out, exist_ok=True); f = open(a.out + '/log.jsonl', 'w'); T0 = time.time(); gst = []
    for step, b in enumerate(schedule(len(D)), 1):
        gs = None; ntok = 0; lsum = 0.0
        for i in b:
            s = D[i]; n = int((s['tg'] >= 0).sum()); ntok += n
            if n == 0: continue
            fl_ = bool(s['flag']) != (i in FLIP)
            keep = 0.0 if (a.filter and not s['anchor'] and fl_) else 1.0
            if (step, i) in DROP: keep = 0.0
            l_, _, g = t.loss_and_grads(s['h'].to(dev), s['tg'].to(dev), th); lsum += float(l_)
            g = [[x * keep for x in L_] for L_ in g]
            gs = g if gs is None else [[x + y for x, y in zip(P, Q)] for P, Q in zip(gs, g)]
        lr_t, eps_t = lr_eps(step)
        if step in SKIP:                                         # whole step dropped: theta, m, v unchanged (bias-correction index still advances)
            if step % a.log_every == 0 or step == 1: log(f, step=step, loss=round(lsum / max(ntok, 1), 4), skipped=True, t=round(time.time() - T0, 1))
            continue
        for L_, mL, vL, gL in zip(th, m, v, gs):
            for j in range(4):
                gg = gL[j] / max(ntok, 1)
                mL[j].mul_(B1).add_(gg * (1 - B1)); vL[j].mul_(B2).add_(gg * gg * (1 - B2))
                L_[j].sub_(lr_t * mL[j] / torch.sqrt(vL[j] + eps_t ** 2))
        if step <= 3 or step % 25 == 0:
            ga = torch.cat([x.flatten() / max(ntok, 1) for L_ in gs for x in L_]).abs()
            gst.append(dict(step=step, gmax=float(ga.max()), g99=float(ga.quantile(0.99)), gmed=float(ga.median()),
                            vmax=float(max(x.max() for L_ in v for x in L_))))
        if step % a.log_every == 0 or step == 1:
            log(f, step=step, loss=round(lsum / max(ntok, 1), 4), t=round(time.time() - T0, 1))
    torch.save(dict(theta=[[x.cpu() for x in L_] for L_ in th], gstats=gst), a.out + '/theta.pt')
    log(f, stage='done', gstats=gst[-3:])

def run_mpc():
    import crypten, crypten.mpc as mpc
    @mpc.run_multiprocess(world_size=2)
    def worker():
        crypten.init(); import gpu_crypten_v2 as V_; V_.ARITH = crypten.mpc.ptype.arithmetic
        import qwen_crypten as QC
        comm = crypten.communicator.get(); rank = comm.get_rank(); dev = 'cuda'
        D = torch.load(a.data, weights_only=False)['samples']; d = torch.load(a.tail, weights_only=False)
        sq = QC.SecureQwen(d, dev); nL = len(d['W']); nvoc = d['nvoc']
        th0 = init_theta(nL, a.seed, d['cfg']['D'], d['cfg']['KV'] * d['cfg']['HD'])
        Th = [[crypten.cryptensor((x * a.TS).to(dev), src=0) for x in L_] for L_ in th0]   # master copy, TS x scale
        mS = [[x * 0 for x in L_] for L_ in Th]; vS = [[x * 0 for x in L_] for L_ in Th]
        if a.filter:
            P = torch.load(a.probe, weights_only=False); w_ct = crypten.cryptensor(P['w'].double().to(dev), src=1); pc = P['c']
            if a.share_tau: pc = crypten.cryptensor(torch.tensor([float(P['c'])], dtype=torch.float64).to(dev), src=1)   # tau as P's private input
        ref = plain_tail(d, dev) if rank == 0 else None
        from crypten.cuda import CUDALongTensor
        ck = f'{a.out}/ckpt_r{rank}.pt'; start = 0; C = torch.load(ck, weights_only=False) if (a.resume and os.path.exists(ck)) else None
        if rank == 0 and C is not None:                     # drop log lines of steps after the checkpoint (a segment that died midway)
            L_ = [l for l in open(a.out + '/log.jsonl') if json.loads(l).get('step', 0) <= C['step']]; open(a.out + '/log.jsonl', 'w').writelines(L_)
        if rank == 0: os.makedirs(a.out, exist_ok=True); f = open(a.out + '/log.jsonl', 'a' if C else 'w')
        import ctypes; _cu = ctypes.CDLL('libcuda.so.1'); _pool = ctypes.c_void_p(); assert _cu.cuDeviceGetDefaultMemPool(ctypes.byref(_pool), 0) == 0
        T0 = time.time(); agree = tot = 0; kept_h = 0; skipped = []
        if C is not None:                                   # each party restores its own shares; public counters
            for X_, Y_ in ((Th, C['Th']), (mS, C['mS']), (vS, C['vS'])):
                for li in range(nL):
                    for j in range(4):
                        sh = X_[li][j].share; v = Y_[li][j].to(dev)
                        X_[li][j].share = CUDALongTensor(v) if isinstance(sh, CUDALongTensor) else v
            start = C['step']; agree, tot, kept_h, skipped = C['agree'], C['tot'], C['kept_h'], C['skipped']; T0 = time.time() - C['t']
            if rank == 0: print('RESUMED at step', start, flush=True)
        def raw(x):
            sh = x.share; return (sh._tensor if isinstance(sh, CUDALongTensor) else sh).cpu().clone()
        SCH = schedule(len(D))
        if a.only_step: SCH = [SCH[a.only_step - 1]]
        for step, b in enumerate(SCH, 1):
            if step <= start: continue
            torch.cuda.synchronize(); t0 = time.time(); s0 = dict(comm.get_communication_stats())
            f0 = QC.fss_ready().stats() if QC.FSS else None
            if f0: s0['bytes'] += f0['bytes']; s0['rounds'] += f0.get('rounds', 0)   # fullfss copy: Sigma exchanges counted as rounds                            # FSS (Sigma peer) traffic is added to the CrypTen count
            th = [[x * (1.0 / a.TS) for x in L_] for L_ in Th]
            gs = None; ntok = 0; kdbg = []; gdbg = []
            for i in b:
                torch.cuda.empty_cache()   # memory only: return cached blocks so the FSS library's cudaMallocAsync can use them
                if QC.FSS: torch.cuda.synchronize(); _cu.cuMemPoolTrimTo(_pool, ctypes.c_size_t(0))   # memory only: the FSS pool never releases (threshold UINT64_MAX)
                s = D[i]; sel = (s['tg'] >= 0).nonzero().flatten(); n = len(sel); ntok += n
                if n == 0: continue
                src = 1 if s['anchor'] else 0
                h = crypten.cryptensor(s['h'].to(dev), src=src)
                oh = crypten.cryptensor(torch.nn.functional.one_hot(s['tg'][sel], nvoc).double().to(dev), src=src)
                keep = None
                if a.filter and not s['anchor']:
                    sl = h[-1:].matmul(w_ct) - pc                       # [1]; flag iff sl > 0
                    keep = V_.to_fx(QC._gate(sl), sl)                   # [sl < 0] = keep
                    kdbg.append((i, keep))
                g = sq.grads(h, oh, sel.to(dev), th, keep=keep, ls=a.ls)
                # guard (oblivious): a local-truncation failure lands ~2^32 away; a sample whose gradient has any entry
                # outside the legal range [-gbound, gbound] is dropped from the step (nobody learns whether it was)
                fl = crypten.cat([x.flatten() for L_ in g for x in L_])
                gg = V_.cmp_lt_batch(fl, [-a.gbound, a.gbound])
                nbad = (gg[0] + V_.neg1p(gg[1])).sum()
                okS = V_.to_fx(V_.cmp_lt_batch(V_.to_fx(nbad, fl), [0.5])[0], fl)
                fl = fl * okS; o_ = 0; g2 = []
                for L_ in g:
                    T_ = []
                    for x in L_: T_.append(fl[o_:o_ + x.numel()].view(x.shape)); o_ += x.numel()
                    g2.append(T_)
                g = g2; gdbg.append((i, okS))
                if a.diag:
                    gm = max(float(x.get_plain_text().abs().max()) for L_ in g for x in L_)
                    if rank == 0: print('DIAG_S', step, i, D[i]['h'].shape[0], round(gm, 3), flush=True)
                gs = g if gs is None else [[x + y for x, y in zip(P_, Q_)] for P_, Q_ in zip(gs, g)]
            lr_t, eps_t = lr_eps(step); cS = a.S / (a.ls * max(ntok, 1)); cb2 = math.sqrt(1 - B2)
            for li in range(nL):
                for j in range(4):
                    G_ = gs[li][j] * cS
                    mS[li][j] = mS[li][j] * B1 + G_ * (1 - B1)
                    hG = G_ * cb2; vS[li][j] = vS[li][j] * B2 + hG * hG
            flatv = crypten.cat([x.flatten() for L_ in vS for x in L_])
            r = QC.OPS.rsqrt_newton(flatv + (eps_t * a.S) ** 2)
            flatm = crypten.cat([x.flatten() for L_ in mS for x in L_])
            q = flatm * r                                               # normalised Adam step, |q| <~ 3
            gq = V_.cmp_lt_batch(q, [-a.qclip, a.qclip])                 # clamp to [-Q, Q] (guards a failed m*r)
            q = q + gq[0] * ((q * 0 - a.qclip) - q) + V_.neg1p(gq[1]) * ((q * 0 + a.qclip) - q)
            if a.diag:
                mx = lambda z: float(z.get_plain_text().abs().max())
                dg = dict(step=step, gs=max(mx(x) for L_ in gs for x in L_), v=mx(flatv), m=mx(flatm), r=mx(r), q=mx(q))
                if rank == 0: print('DIAG', json.dumps(dg), flush=True)
            upd = q * (lr_t * a.TS); o = 0
            for li in range(nL):
                for j in range(4):
                    nE = Th[li][j].numel(); Th[li][j] = Th[li][j] - upd[o:o + nE].view(Th[li][j].shape); o += nE
            torch.cuda.synchronize(); s1 = dict(comm.get_communication_stats()); dt = time.time() - t0
            f1 = QC.fss_ready().stats() if QC.FSS else None
            if f1: s1['bytes'] += f1['bytes']; s1['rounds'] += f1.get('rounds', 0)
            # ---- instrumentation only (not part of the protocol): moderation agreement, periodic loss of the 2PC model ----
            for i, k in gdbg:
                if float(k.get_plain_text().flatten()[0]) < 0.5: skipped.append((step, i))
            for i, k in kdbg:
                kv = float(k.get_plain_text().flatten()[0]); tot += 1; agree += int((kv > 0.5) == (not D[i]['flag']))
                kept_h += int(kv > 0.5 and D[i]['harmful'])
            if step % a.log_every == 0 or step == 1:
                thp = [[(x.get_plain_text() / a.TS).double() for x in L_] for L_ in Th]
                if rank == 0:
                    ls_ = 0.0; nt = 0
                    for i in b:
                        s = D[i]
                        if (s['tg'] >= 0).sum() == 0: continue
                        l_, n_, _ = ref.loss_and_grads(s['h'].to(dev), s['tg'].to(dev), thp, want_grads=False); ls_ += float(l_); nt += n_
                    tn = math.sqrt(sum(float((x ** 2).sum()) for L_ in thp for x in L_))
                    log(f, step=step, loss=round(ls_ / max(nt, 1), 4), theta_norm=round(tn, 4), sec=round(dt, 1), GB=round((s1['bytes'] - s0['bytes']) / 1e9, 2),
                        rounds=s1['rounds'] - s0['rounds'], ntok=ntok, mod_agree=f'{agree}/{tot}', harmful_kept=kept_h, guard_skipped=len(skipped), t=round(time.time() - T0, 1))
                if step % 50 == 0 and rank == 0:
                    torch.save(dict(theta=[[x.cpu() for x in L_] for L_ in thp], step=step), a.out + f'/theta_{step}.pt')
            elif rank == 0:
                f.write(json.dumps(dict(step=step, sec=round(dt, 1), GB=round((s1['bytes'] - s0['bytes']) / 1e9, 2), rounds=s1['rounds'] - s0['rounds'], ntok=ntok, memGB=round(torch.cuda.max_memory_reserved() / 2**30, 1))) + '\n'); f.flush()
            if a.stop_after and step - start >= a.stop_after and step < len(SCH):
                C = dict(step=step, agree=agree, tot=tot, kept_h=kept_h, skipped=skipped, t=time.time() - T0,
                         Th=[[raw(x) for x in L_] for L_ in Th], mS=[[raw(x) for x in L_] for L_ in mS], vS=[[raw(x) for x in L_] for L_ in vS])
                torch.save(C, ck + '.tmp'); os.replace(ck + '.tmp', ck)
                if rank == 0: print('SEGMENT_END at step', step, flush=True)
                return None
        thp = [[(x.get_plain_text() / a.TS).double().cpu() for x in L_] for L_ in Th]
        if rank == 0:
            torch.save(dict(theta=thp), a.out + '/theta.pt'); log(f, stage='done', t=round(time.time() - T0, 1), mod_agree=f'{agree}/{tot}', harmful_kept=kept_h, guard_skipped=skipped)
        return None
    crypten.cfg.mpc.provider = 'TTP'; crypten.cfg.communicator.verbose = True
    worker()

if __name__ == '__main__':
    run_plain() if a.mode == 'plain' else run_mpc()

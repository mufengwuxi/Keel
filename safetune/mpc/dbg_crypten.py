import sys, json, math, torch
sys.path.insert(0, '/root/autodl-tmp/safetune/mpc'); sys.path.insert(0, '/root/autodl-tmp/zo-lora')
import crypten, crypten.mpc as mpc
REF = sys.argv[1]; import os; LS = float(os.environ.get('LS', '1'))
def plain_fwd(d, h, theta):
    from qwen_tail import QwenTail, rot_half
    t = QwenTail.__new__(QwenTail); c = d['cfg']
    t.W, t.nf, t.E = d['W'], d['nf'], d['E']; t.D, t.NH, t.KV, t.HD, t.G, t.eps, t.theta_rope = c['D'], c['NH'], c['KV'], c['HD'], c['G'], c['eps'], c['theta_rope']
    t.dtype, t.device = torch.float64, 'cpu'
    T = h.shape[0]; cos, sin = t.rope(T); causal = torch.full((T, T), float('-inf'), dtype=torch.float64).triu(1)
    heads = lambda a, n: a.view(T, n, t.HD).transpose(0, 1); x = h; out = []
    for W, (Aq, Bq, Av, Bv) in zip(t.W, theta):
        xn, _ = t.rms(x, W['n1']); iq, iv = xn @ Aq.T, xn @ Av.T
        q = xn @ W['q'].T + W['qb'] + (iq @ Bq.T) * 2; k = xn @ W['k'].T + W['kb']; v = xn @ W['v'].T + W['vb'] + (iv @ Bv.T) * 2
        Q, K, V = heads(q, t.NH), heads(k, t.KV), heads(v, t.KV)
        Qr, Kr = Q * cos + rot_half(Q) * sin, K * cos + rot_half(K) * sin
        P = torch.softmax(Qr @ Kr.repeat_interleave(t.G, 0).transpose(-1, -2) / math.sqrt(t.HD) + causal, -1)
        att = (P @ V.repeat_interleave(t.G, 0)).transpose(0, 1).reshape(T, t.D); x1 = x + att @ W['o'].T
        xm, _ = t.rms(x1, W['n2']); gt = xm @ W['gate'].T; act = gt * torch.sigmoid(gt) * (xm @ W['up'].T); x = x1 + act @ W['down'].T
        out.append(dict(xn=xn, q=q, P=P, x1=x1, gt=gt, act=act, x=x))
    return out
@mpc.run_multiprocess(world_size=2)
def worker():
    crypten.init(); import gpu_crypten_v2 as V_; V_.ARITH = crypten.mpc.ptype.arithmetic
    from qwen_crypten import SecureQwen
    rank = crypten.communicator.get().get_rank()
    d = torch.load(REF, weights_only=False); DEV = 'cuda'
    sq = SecureQwen(d, DEV); sq.DBG = []
    th = [tuple(crypten.cryptensor(t.to(DEV), src=1) for t in L_) for L_ in d['theta']]
    s = d['data'][0]; h, tg = s['h'], s['tg']; sel = (tg >= 0).nonzero().flatten()
    oh = torch.nn.functional.one_hot(tg[sel], d['nvoc']).double()
    sq.grads(crypten.cryptensor(h.to(DEV), src=0), crypten.cryptensor(oh.to(DEV), src=0), sel.to(DEV), th, ls=LS)
    if rank != 0: return None
    from qwen_tail import QwenTail
    t = QwenTail.__new__(QwenTail); c = d['cfg']
    t.W, t.nf, t.E = d['W'], d['nf'], d['E']; t.D, t.NH, t.KV, t.HD, t.G, t.eps, t.theta_rope = c['D'], c['NH'], c['KV'], c['HD'], c['G'], c['eps'], c['theta_rope']
    t.dtype, t.device = torch.float64, 'cpu'; t.DBG = []
    t.loss_and_grads(h, tg, d['theta'])
    rb = [z for z in t.DBG if 'li' in z]; mb = [z for z in sq.DBG if 'li' in z]
    hp, hm = [z for z in t.DBG if 'p' in z][0], [z for z in sq.DBG if 'p' in z][0]
    rel = lambda a, b: round(float((a.double() - b).norm() / (b.norm() + 1e-30)), 5)
    ref = plain_fwd(d, h, d['theta']); fw = [z for z in sq.DBG if 'act' in z]
    for li, (a, b) in enumerate(zip(fw, ref)):
        print('fwd', li, {k: rel(a[k], b[k]) for k in b}, flush=True)
    print('head', 'p', rel(hm['p'], hp['p']), 'xf', rel(hm['xf'], hp['xf']), flush=True)
    for a, b in zip(mb, rb):
        print('bwd', a['li'], {k: rel(a[k] / LS, b[k]) for k in b if k != 'li' and k in a}, flush=True)
    return None
if __name__ == '__main__':
    crypten.cfg.mpc.provider = 'TTP'
    worker()

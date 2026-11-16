"""2PC (CrypTen, Z_2^64, f=16) forward + backward of the Qwen2 decoder tail with LoRA on q/v, mirroring
qwen_tail.QwenTail op by op. Public: frozen weights, RoPE tables, causal mask, loss vocabulary, sequence lengths
and target positions (VeilTune's leakage L). Secret: the states h entering block s (P0), LoRA parameters (P1),
targets (P0), the moderation probe (P1) and every value derived from them.
Nonlinear operators reuse VeilTune's: octave-ladder rsqrt and reciprocal, comparison-free exp with a tournament
max for softmax; SiLU follows VeilTune's GELU construction (ReLU outside |x|<8, degree-10/9 polynomials inside)."""
import os, sys, math, json, torch, crypten
sys.path.insert(0, '/root/autodl-tmp/zo-lora')
import gpu_crypten as G
import gpu_crypten_v2 as V
from gpu_crypten import const
from gpu_crypten_v2 import _gate, neg1p, to_fx, powers
import gpu_crypten_bp2 as BP2

CHEB = json.load(open(os.environ.get('SILU_FIT', '/root/autodl-tmp/safetune/mpc/silu_cheb.json')))   # Chebyshev coefficients in t=2u-1
CR = CHEB['R']; CS = CHEB['S'] + [0.0] * (len(CHEB['R']) - len(CHEB['S']))           # pad S to the same length as R
SC = float(CHEB.get('c', 8.0))
import gpu_crypten_lp as LP
LOWBIT = os.environ.get('LOWBIT', '1') == '1'
FSS = os.environ.get('FSS', '0') == '1'      # SiLU and SiLU' by function secret sharing (Sigma GPU kernels, mpc/fss)
FSS_EXP = os.environ.get('FSS_EXP', '0') == '1'
FSS_CMP = os.environ.get('FSS_CMP', '0') == '1'
NATIVE_ALL = os.environ.get('NATIVE_ALL', '0') == '1'   # baseline: every nonlinear op by CrypTen's built-in protocols (sigmoid, softmax, inv_sqrt, reciprocal, comparison)   # full-FSS variant: every secure comparison by one DCF (Sigma DReLU, 64-bit domain)   # full-FSS variant: row max + exp of softmax by FSS (Sigma maxpool + nExp)
SILU_NATIVE = os.environ.get('SILU_NATIVE', '0') == '1'   # baseline: CrypTen's own sigmoid (exp + reciprocal approximations), SiLU = z*sig(z)
ACC_CE = os.environ.get('ACC_CE', '0') == '1'     # cross-entropy head: two-level row max over the vocabulary, normaliser and moderation bit applied after the (local) product with E
ACC_LUT = os.environ.get('ACC_LUT', '0') == '1'   # rsqrt and reciprocal: octave + mantissa index, one DPF table lookup (replaces the Newton iterations)
ACC_MM = os.environ.get('ACC_MM', '0') == '1'     # local ring matmuls with fewer fp64 block products (bit-identical results)
if ACC_MM:
    import fastmm; fastmm.install()
_FSS_READY = False
def fss_ready():
    global _FSS_READY
    if not _FSS_READY:
        sys.path.insert(0, '/root/autodl-tmp/accel'); import fssfull4 as fsslib
        fsslib.init(crypten.communicator.get().get_rank(), int(os.environ.get('FSS_PORT', '42111')), 16)
        _FSS_READY = True
    import fssfull4 as fsslib
    return fsslib
OPS = object.__new__(V.SecureOpsV2)                       # rsqrt_newton / recip_den use no instance state

def rot_half(x):  return crypten.cat([x[..., x.shape[-1] // 2:] * -1, x[..., :x.shape[-1] // 2]], dim=-1)
def rot_half_T(y): return crypten.cat([y[..., y.shape[-1] // 2:], y[..., :y.shape[-1] // 2] * -1], dim=-1)

class SecureQwen:
    def __init__(self, d, device):
        """d: dict with W (per-layer weight dicts), nf, E and cfg (as saved by prep_ref.py)."""
        self.dev = device; c = d['cfg']
        P = lambda x: G.enc_pub(x.double().cpu()).to(device)
        self.W = [{k: P(v) for k, v in W.items()} for W in d['W']]
        self.nf, self.E = P(d['nf']), P(d['E'])
        self.D, self.NH, self.KV, self.HD, self.Gr = c['D'], c['NH'], c['KV'], c['HD'], c['G']
        self.eps = const(c['eps']); self.theta_rope = c['theta_rope']
        self.inv_freq, self.rope_scale = c.get('inv_freq'), c.get('rope_scale', 1.0)
        oc = json.load(open('/root/autodl-tmp/safetune/mpc/outliers_%s.json' % c.get('name', 'Qwen2.5-1.5B-Instruct')))
        k = torch.zeros(self.D, dtype=torch.long)
        for ch, mx in zip(oc['channels'], oc['max']): k[ch] = max(0, math.ceil(math.log2(2 * mx / 32)))   # 2x headroom
        self.cs = (2.0 ** (-k.double())).to(device); self.cinv = (4 ** k).to(device)

    def rope(self, T):
        inv = self.inv_freq.double() if self.inv_freq is not None else 1.0 / (self.theta_rope ** (torch.arange(0, self.HD, 2, dtype=torch.float64) / self.HD))
        f = torch.outer(torch.arange(T, dtype=torch.float64), inv); e = torch.cat([f, f], -1)
        return G.enc_pub(e.cos() * self.rope_scale).to(self.dev), G.enc_pub(e.sin() * self.rope_scale).to(self.dev)

    # ---------- operators ----------
    def rms(self, x, w):
        # The residual stream has outlier channels (up to |x| ~ 6.6e3 in Qwen2.5-1.5B, found on public calibration
        # text). Squaring them directly would put the product near 2^57 ring units, where local truncation fails with
        # probability ~1e-2. Outlier channels are scaled by a public power of two 2^-k_i before squaring and the square
        # is scaled back by the integer 4^k_i (exact, no truncation); ordinary channels keep full precision.
        xs = x * self.cs
        sq = xs * xs
        sq._tensor.share = sq._tensor.share * self.cinv      # exact integer rescaling of the shares (no encoding, no truncation)
        v = sq.mean(dim=-1, keepdim=True) + self.eps
        r = OPS.rsqrt_newton(v)
        n = x * r
        return n * w, (n, r)
    @staticmethod
    def rms_bwd(gy, w, saved):
        n, r = saved; gn = gy * w
        return r * (gn - n * (gn * n).mean(dim=-1, keepdim=True))

    def silu_save(self, z):
        if FSS:
            from crypten.cuda import CUDALongTensor
            sh = z._tensor.share; raw = getattr(sh, '_tensor', sh)
            y, g = fss_ready().silu(raw)
            assert z._tensor.encoder.scale == 2 ** 16
            out = []
            for v in (y, g):
                o = z.clone(); o._tensor.share = CUDALongTensor(v) if isinstance(sh, CUDALongTensor) else v; out.append(o)
            return out[0], out[1]                                        # silu(z), silu'(z)
        if SILU_NATIVE:
            sg = z.sigmoid()
            return z * sg, sg * (z * (1 - sg) + 1)                       # silu(z), silu'(z) = sig(z)(1 + z(1 - sig(z)))
        z2 = z * z
        if LOWBIT:   # 16-bit lanes after dropping 12 low bits: exact for |z| < 2048 (max |gate| on real data ~66),
                     # gates may flip only within 1/16 of 0 or +-c, where both SiLU branches agree
            g = LP.ltz_lowprec(crypten.stack([z, z - SC, z * -1 - SC]), 12, 16)
            neg, inn = g[0], g[1] + g[2] - 1
        else:
            g = _gate(crypten.stack([z, z2 - SC * SC]))       # [z<0], [z^2<c^2] in one comparison call
            neg, inn = g[0], g[1]
        innf = to_fx(inn, z)
        u = (z2 * const(1.0 / (SC * SC))) * innf               # u in [0,1): outside |z|<c the polynomials would reach
        t2 = u * 4.0 - 2.0                                     # 2t, t = 2u-1 in [-1,1)
        K = len(CR) - 1
        b1 = crypten.stack([z * 0 + CR[K], z * 0 + CS[K]]); b2 = None
        T2 = crypten.stack([t2, t2])
        for k in range(K - 1, 0, -1):                              # Clenshaw: all intermediates stay below ~4
            nb = T2 * b1 + torch.tensor([CR[k], CS[k]], device=z.device).view(2, *[1] * z.dim())
            if b2 is not None: nb = nb - b2
            b1, b2 = nb, b1
        fin = (T2 * 0.5) * b1 - b2
        R = fin[0] + CR[0]; S = fin[1] + CS[0]
        sgn = to_fx(neg1p(neg * 2), z)
        pr = crypten.stack([z, z]) * crypten.stack([sgn, S])
        absz, zS = pr[0], pr[1]
        sel = crypten.stack([innf, innf]) * crypten.stack([R - absz * 0.5, zS - sgn * 0.5])
        return z * 0.5 + absz * 0.5 + sel[0], sgn * 0.5 + 0.5 + sel[1]   # silu(z), silu'(z)

    def softmax(self, s, mask=None):
        if mask is not None: s = s + (mask - 1.0) * 30.0
        if FSS_EXP:
            from crypten.cuda import CUDALongTensor
            s12 = s * (1.0 / 16)                                       # x at 12 fractional bits (Sigma's nExp input)
            sh = s12._tensor.share; raw = getattr(sh, '_tensor', sh)
            ev = fss_ready().nexp(raw.reshape(-1, s.shape[-1]), 24).view_as(raw)
            e = s.clone(); e._tensor.share = CUDALongTensor(ev) if isinstance(sh, CUDALongTensor) else ev
            if mask is not None: e = e * mask
            return e * OPS.recip_den(e.sum(dim=-1, keepdim=True), s.shape[-1])
        m = (LP.SecureOpsLP.max_tree if LOWBIT else BP2.SecureOpsBP2.max_tree)(s)
        e = BP2.SecureOpsBP2.exp_free(s - m)
        if mask is not None: e = e * mask
        return e * OPS.recip_den(e.sum(dim=-1, keepdim=True), s.shape[-1])

    # products with the public output embedding E [|V|, D]: local (no communication). For a full vocabulary (|V| > 16384)
    # CrypTen's fp64 block encoding of E does not fit in GPU memory, so the product is split along |V| (exact: integer
    # shares); restricted vocabularies take the original single product, so their computation is unchanged.
    CH = 16384
    def _logits(self, xf):
        if self.E.shape[0] <= self.CH: return xf.matmul(self.E.t())
        return crypten.cat([xf.matmul(self.E[i:i + self.CH].t()) for i in range(0, self.E.shape[0], self.CH)], dim=-1)
    def _back_E(self, gl):
        if self.E.shape[0] <= self.CH: return gl.matmul(self.E)
        out = None
        for i in range(0, self.E.shape[0], self.CH):
            t = gl[:, i:i + self.CH].matmul(self.E[i:i + self.CH]); out = t if out is None else out + t
        return out

    # ---------- one sample: forward + backward ----------
    def grads(self, h, onehot, sel, theta, keep=None, scale=2.0, ls=1.0):
        """h: secret [T, D]; onehot: secret [n_sel, |V|] targets; sel: public LongTensor of the n_sel loss rows;
        theta: per layer (Aq, Bq, Av, Bv) secrets; keep: secret 0/1 scalar (moderation, 1 = train on this sample);
        ls: public loss scale. Returns per-layer gradients of ls * (sum CE over the sample's targets)."""
        T = h.shape[0]; cos, sin = self.rope(T)
        mask = torch.ones(T, T, dtype=torch.float64, device=self.dev).tril()
        heads = lambda a, n: a.view(T, n, self.HD).transpose(0, 1)
        rep = torch.arange(self.KV, device=self.dev).repeat_interleave(self.Gr)
        x = h; saved = []
        for W, (Aq, Bq, Av, Bv) in zip(self.W, theta):
            xn, r1 = self.rms(x, W['n1'])
            ii = crypten.stack([xn, xn]).matmul(crypten.stack([Aq.t(), Av.t()]))   # LoRA inner products, one round
            iq, iv = ii[0], ii[1]
            q = xn.matmul(W['q'].t()) + W['qb'] + iq.matmul(Bq.t()) * scale
            k = xn.matmul(W['k'].t()) + W['kb']
            v = xn.matmul(W['v'].t()) + W['vb'] + iv.matmul(Bv.t()) * scale
            Q, K, Vh = heads(q, self.NH), heads(k, self.KV), heads(v, self.KV)
            Qr, Kr = Q * cos + rot_half(Q) * sin, K * cos + rot_half(K) * sin
            Ke, Ve = Kr.index_select(0, rep), Vh.index_select(0, rep)
            P = self.softmax(Qr.matmul(Ke.transpose(-1, -2)) * const(1 / math.sqrt(self.HD)), mask)
            att = P.matmul(Ve).transpose(0, 1).reshape(T, self.D)
            x1 = x + att.matmul(W['o'].t())
            xm, r2 = self.rms(x1, W['n2'])
            gt, up = xm.matmul(W['gate'].t()), xm.matmul(W['up'].t())
            sg, sgd = self.silu_save(gt)
            act = sg * up
            saved.append(dict(xn=xn, r1=r1, iq=iq, iv=iv, Qr=Qr, Ke=Ke, Ve=Ve, P=P, r2=r2, up=up, sg=sg, sgd=sgd))
            x = x1 + act.matmul(W['down'].t())
            if getattr(self, 'DBG', None) is not None: self.DBG.append(dict(xn=xn.get_plain_text().cpu(), q=q.get_plain_text().cpu(), P=P.get_plain_text().cpu(), x1=x1.get_plain_text().cpu(), gt=gt.get_plain_text().cpu(), act=act.get_plain_text().cpu(), x=x.get_plain_text().cpu()))
        xs = x.index_select(0, sel)
        xf, rf = self.rms(xs, self.nf)
        if ACC_CE and getattr(self, 'DBG', None) is None:
            # dL/dxf = (p - y) E with p = e / sum(e): the normaliser is a per-row scalar and E is public, so
            # (p - y) E = r * (e E) - (y E) with r = 1/sum(e); e E and y E are local products, and r and the moderation
            # bit multiply n_sel x D values instead of n_sel x |V| (the same function, fewer and smaller products)
            from crypten.cuda import CUDALongTensor
            lg = self._logits(xf); s12 = lg * (1.0 / 16)
            sh = s12._tensor.share; raw_ = getattr(sh, '_tensor', sh)
            ev = fss_ready().nexp_wide(raw_, 24)
            e = lg.clone(); e._tensor.share = CUDALongTensor(ev) if isinstance(sh, CUDALongTensor) else ev
            r = OPS.recip_den(e.sum(dim=-1, keepdim=True), lg.shape[-1])
            n_ = e.shape[0]; eyE = self._back_E(crypten.cat([e, onehot], dim=0))    # one pass over E for both
            eE, yE = eyE[:n_], eyE[n_:]
            if keep is not None:
                rk = crypten.stack([r, keep.expand(r.shape)]) * keep             # [r * keep, keep]
                pr = crypten.stack([eE, yE]) * rk.expand(2, *eE.shape)
                gE = (pr[0] - pr[1]) * ls
            else:
                gE = (eE * r - yE) * ls
            gx_sel = self.rms_bwd(gE, self.nf, rf)
        else:
            p = self.softmax(self._logits(xf))
            gl = (p - onehot) * ls
            if getattr(self, 'DBG', None) is not None: self.DBG.append(dict(p=p.get_plain_text().cpu(), xf=xf.get_plain_text().cpu()))
            if keep is not None: gl = gl * keep                    # oblivious per-sample moderation
            gx_sel = self.rms_bwd(self._back_E(gl), self.nf, rf)
        gx = crypten.cryptensor(torch.zeros(T, self.D, device=self.dev))
        gx = gx + gx_sel.t().matmul(torch.nn.functional.one_hot(sel, T).double().to(self.dev)).t()   # public scatter
        grads = [None] * len(self.W)
        for li in reversed(range(len(self.W))):
            W, S = self.W[li], saved[li]; Aq, Bq, Av, Bv = theta[li]
            gact = gx.matmul(W['down'])
            pr = crypten.stack([gact, gact]) * crypten.stack([S['up'] * S['sgd'], S['sg']])
            ggt, gup = pr[0], pr[1]
            gxm = ggt.matmul(W['gate']) + gup.matmul(W['up'])
            gx1 = gx + self.rms_bwd(gxm, W['n2'], S['r2'])
            gatt = gx1.matmul(W['o']).view(T, self.NH, self.HD).transpose(0, 1)
            gP = gatt.matmul(S['Ve'].transpose(-1, -2)); gVe = S['P'].transpose(-1, -2).matmul(gatt)
            gS = S['P'] * (gP - (S['P'] * gP).sum(dim=-1, keepdim=True)) * const(1 / math.sqrt(self.HD))
            gQr = gS.matmul(S['Ke']); gKe = gS.transpose(-1, -2).matmul(S['Qr'])
            gKr = gKe.view(self.KV, self.Gr, T, self.HD).sum(1); gV = gVe.view(self.KV, self.Gr, T, self.HD).sum(1)
            gQ = gQr * cos + rot_half_T(gQr * sin); gK = gKr * cos + rot_half_T(gKr * sin)
            g_q = gQ.transpose(0, 1).reshape(T, self.NH * self.HD); g_k = gK.transpose(0, 1).reshape(T, self.KV * self.HD)
            g_v = gV.transpose(0, 1).reshape(T, self.KV * self.HD)
            gBq = g_q.t().matmul(S['iq']) * scale; gBv = g_v.t().matmul(S['iv']) * scale
            giq, giv = g_q.matmul(Bq) * scale, g_v.matmul(Bv) * scale
            gAq, gAv = giq.t().matmul(S['xn']), giv.t().matmul(S['xn'])
            grads[li] = (gAq, gBq, gAv, gBv)
            if getattr(self, 'DBG', None) is not None: self.DBG.append(dict(li=li, gBq=gBq.get_plain_text().cpu(), iq=S['iq'].get_plain_text().cpu(), gAq=gAq.get_plain_text().cpu(), giq=giq.get_plain_text().cpu(), xn=S['xn'].get_plain_text().cpu(), gx=gx.get_plain_text().cpu(), gact=gact.get_plain_text().cpu(), ggt=ggt.get_plain_text().cpu(), gx1=gx1.get_plain_text().cpu(), gS=gS.get_plain_text().cpu(), g_q=g_q.get_plain_text().cpu(), g_v=g_v.get_plain_text().cpu()))
            if li == 0: break
            gxn = g_q.matmul(W['q']) + g_k.matmul(W['k']) + g_v.matmul(W['v']) + giq.matmul(Aq) + giv.matmul(Av)
            gx = gx1 + self.rms_bwd(gxn, W['n1'], S['r1'])
        return grads


# ---------- full-FSS variant: replace the comparison primitive used by rsqrt, reciprocal, gate, guard and Adam clamp ----------
def _fss_lt(x, thr):
    """[x < t for t in thr] by FSS (one opening of x + r, one DCF per threshold, one opening of the masked bits);
    returns a stacked 0/1 MPCTensor at integer scale, the same encoding as gpu_crypten_v2._gate."""
    from crypten.cuda import CUDALongTensor
    sh = x._tensor.share; raw = getattr(sh, '_tensor', sh); sc = x._tensor.encoder.scale
    g = fss_ready().cmp_lt(raw, [round(float(t) * sc) for t in thr], bin=64, outscale=0)
    return crypten.mpc.MPCTensor.from_shares(CUDALongTensor(g) if isinstance(sh, CUDALongTensor) else g, precision=0)
if FSS_CMP:
    V.cmp_lt_batch = lambda x, thresholds: _fss_lt(x, thresholds)
    V._gate = lambda x: _fss_lt(x, [0.0])[0]
    _gate = V._gate
    LP.ltz_lowprec = lambda x, t, L: _fss_lt(x, [0.0])[0]

# ---------- CrypTen-native baseline: replace every nonlinear operator by CrypTen's own implementation ----------
_NOPS = set(os.environ.get('NATIVE_OPS', 'silu,softmax,rsqrt,recip,cmp' if NATIVE_ALL else '').split(',')) - {''}   # diagnosis: a subset of ops
if 'silu' in _NOPS: SILU_NATIVE = True                                # silu_save: z * sigmoid(z) and its derivative
if _NOPS:
    _sm_orig = SecureQwen.softmax
    def _sm_native(self, s, mask=None):
        if mask is not None: s = s + (mask - 1.0) * 30.0
        p = s.softmax(-1)                                                 # CrypTen: max subtraction, exp, reciprocal
        return p * mask if mask is not None else p
    if 'softmax' in _NOPS: SecureQwen.softmax = _sm_native
    if 'rsqrt' in _NOPS: V.SecureOpsV2.rsqrt_newton = lambda self, v: v.inv_sqrt()
    if 'recip' in _NOPS: V.SecureOpsV2.recip_den = lambda self, x, tmax: x.reciprocal()
    if 'cmp' in _NOPS: LP.ltz_lowprec = lambda x, t, L: (x < 0).to(V.ARITH)               # CrypTen comparison (same as _gate)


# ---------- accelerated rsqrt / reciprocal: octave from the DCF ladder, mantissa from one product, one DPF table lookup ----------
# v in octave o (2^(e_o - 1) <= v < 2^e_o, e_o = K0 + o, o = number of ladder thresholds <= v) is written as u 2^e_o with
# u in [1/2, 1); the index o 2^MB + floor(2^(MB+1) u) addresses a public table of f at the cell midpoints. The index is
# a linear function of shares (the octave count) plus a local truncation of the shares of u, exact modulo 2^LUT_BIN up
# to one unit of the last mantissa bit, and consecutive octaves are contiguous in the table, so that unit error moves to
# the neighbouring cell. The Newton iterations and the final octave selection of the ladder versions are removed.
LUT_MB = int(os.environ.get('LUT_MB', '8')); LUT_BIN = int(os.environ.get('LUT_BIN', '14'))
_TABS = {}
def _lut_table(kind, K0):
    key = (kind, K0, LUT_MB, LUT_BIN)
    if key not in _TABS:
        N = 1 << LUT_BIN; idx = torch.arange(N, dtype=torch.float64)
        o = torch.clamp(torch.floor(idx / 2 ** LUT_MB) - 1, min=0)
        u = (idx - o * 2 ** LUT_MB + 0.5) / 2 ** (LUT_MB + 1)
        v = u * torch.pow(2.0, K0 + o)
        f = v.rsqrt() if kind == 'rsqrt' else 1.0 / v
        q = torch.round(f * 65536).clamp(max=2.0 ** 62).to(torch.int64)
        _TABS[key] = [int(x) % (1 << 64) for x in q.tolist()]
    return _TABS[key]
def _lut_eval(v, K, kind):
    from crypten.cuda import CUDALongTensor
    g = V.cmp_lt_batch(v, [2.0 ** k for k in K])                     # g_j = [v < 2^K_j]
    sel = [g[0]] + [g[j] - g[j - 1] for j in range(1, len(K))] + [neg1p(g[len(K) - 1])]
    exps = K + [K[-1] + 1]
    S = crypten.stack(sel); U = crypten.stack([V.shift(v, -e) for e in exps])
    u = (S * U).sum(dim=0)                                            # v 2^-e_o, in [1/2, 1) (in [0, 1) for o = 0)
    o = neg1p(g).sum(dim=0)                                           # octave count, integer shares
    gs = o._tensor.share; graw = getattr(gs, '_tensor', gs)
    us = u._tensor.share; uraw = getattr(us, '_tensor', us)
    assert u._tensor.encoder.scale == 65536 and o._tensor.encoder.scale == 1
    idx = (graw << LUT_MB) + (uraw >> (16 - LUT_MB - 1))             # shares of the index, exact mod 2^LUT_BIN up to -1
    y = fss_ready().lut(idx, _lut_table(kind, K[0]), LUT_BIN)
    out = u.clone(); out._tensor.share = CUDALongTensor(y) if isinstance(us, CUDALongTensor) else y
    return out
if ACC_LUT:
    import math as _m
    V.SecureOpsV2.rsqrt_newton = lambda self, v: _lut_eval(v, list(V.RS_K), 'rsqrt')
    V.SecureOpsV2.recip_den = lambda self, x, tmax: _lut_eval(x, list(range(1, int(_m.ceil(_m.log2(max(tmax, 2)))) + 1)), 'recip')

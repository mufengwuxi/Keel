"""Functional Qwen2 decoder tail (blocks s..L-1, final RMSNorm, tied LM head) with LoRA on q_proj/v_proj,
written op by op with an explicit backward pass, as the plaintext reference for the 2PC implementation.
One sample at a time is packed into a sequence; position ids restart at 0 for every sample."""
import math, torch

def rot_half(x):  x1, x2 = x.chunk(2, -1); return torch.cat([-x2, x1], -1)
def rot_half_T(y): y1, y2 = y.chunk(2, -1); return torch.cat([y2, -y1], -1)

class QwenTail:
    def __init__(self, hf, s, dtype=torch.float64, device='cpu', vocab=None):
        c = hf.config; self.c = c; self.s = s; self.L = c.num_hidden_layers
        self.D, self.NH, self.KV = c.hidden_size, c.num_attention_heads, c.num_key_value_heads
        self.HD = self.D // self.NH; self.G = self.NH // self.KV; self.eps = c.rms_norm_eps
        g = lambda t: t.detach().to(device, dtype)
        gb = lambda m: g(m.bias) if m.bias is not None else torch.zeros(m.out_features, dtype=dtype, device=device)   # Llama: no q/k/v bias
        self.W = []
        for i in range(s, self.L):
            l = hf.model.layers[i]; a = l.self_attn; m = l.mlp
            self.W.append(dict(n1=g(l.input_layernorm.weight), q=g(a.q_proj.weight), qb=gb(a.q_proj), k=g(a.k_proj.weight), kb=gb(a.k_proj),
                               v=g(a.v_proj.weight), vb=gb(a.v_proj), o=g(a.o_proj.weight), n2=g(l.post_attention_layernorm.weight),
                               gate=g(m.gate_proj.weight), up=g(m.up_proj.weight), down=g(m.down_proj.weight)))
        self.nf = g(hf.model.norm.weight); E = g(hf.lm_head.weight)
        self.vocab = vocab                                   # public token subset for the loss (None = full vocabulary)
        self.E = E if vocab is None else E[vocab]
        self.theta_rope = c.rope_parameters['rope_theta'] if hasattr(c, 'rope_parameters') and c.rope_parameters else c.rope_theta
        # inverse frequencies exactly as HF computes them (Llama 3 applies a frequency-dependent rescaling, Qwen2 does not)
        self.inv_freq = hf.model.rotary_emb.inv_freq.detach().double().cpu()
        self.rope_scale = float(getattr(hf.model.rotary_emb, 'attention_scaling', 1.0))
        self.dtype, self.device = dtype, device

    def rope(self, T):
        inv = getattr(self, 'inv_freq', None)
        inv = inv.to(self.device) if inv is not None else 1.0 / (self.theta_rope ** (torch.arange(0, self.HD, 2, dtype=torch.float64, device=self.device) / self.HD))
        f = torch.outer(torch.arange(T, dtype=torch.float64, device=self.device), inv); e = torch.cat([f, f], -1)
        sc = getattr(self, 'rope_scale', 1.0)
        return (e.cos() * sc).to(self.dtype), (e.sin() * sc).to(self.dtype)

    # ---------- primitives (plaintext; each has a 2PC counterpart) ----------
    def rms(self, x, w):
        r = (x.pow(2).mean(-1, keepdim=True) + self.eps).rsqrt(); n = x * r
        return n * w, (n, r)
    @staticmethod
    def rms_bwd(gy, w, saved):
        n, r = saved; gn = gy * w
        return r * (gn - n * (gn * n).mean(-1, keepdim=True))
    @staticmethod
    def silu(g): return g * torch.sigmoid(g)
    @staticmethod
    def silu_d(g): s = torch.sigmoid(g); return s * (1 + g * (1 - s))
    @staticmethod
    def softmax(s): return torch.softmax(s, -1)

    def loss_and_grads(self, h, tgt, theta, scale=2.0, want_grads=True):
        """h: [T, D] state entering block s for ONE sample; tgt: [T] next-token targets (-100 = no loss), already shifted
        so that position t predicts tgt[t]; theta: list per layer of (Aq, Bq, Av, Bv). Returns (sum CE over target tokens,
        n_tokens, grads of the SUM)."""
        T = h.shape[0]; cos, sin = self.rope(T)
        causal = torch.full((T, T), float('-inf'), dtype=self.dtype, device=self.device).triu(1)
        heads = lambda a, n: a.view(T, n, self.HD).transpose(0, 1)          # [n, T, HD]
        x = h; saved = []
        for W, (Aq, Bq, Av, Bv) in zip(self.W, theta):
            xn, r1 = self.rms(x, W['n1'])
            iq, iv = xn @ Aq.T, xn @ Av.T
            q = xn @ W['q'].T + W['qb'] + (iq @ Bq.T) * scale
            k = xn @ W['k'].T + W['kb']
            v = xn @ W['v'].T + W['vb'] + (iv @ Bv.T) * scale
            Q, K, V = heads(q, self.NH), heads(k, self.KV), heads(v, self.KV)
            Qr, Kr = Q * cos + rot_half(Q) * sin, K * cos + rot_half(K) * sin
            Ke, Ve = Kr.repeat_interleave(self.G, 0), V.repeat_interleave(self.G, 0)
            P = self.softmax(Qr @ Ke.transpose(-1, -2) / math.sqrt(self.HD) + causal)
            att = (P @ Ve).transpose(0, 1).reshape(T, self.D)
            x1 = x + att @ W['o'].T
            xm, r2 = self.rms(x1, W['n2'])
            gt, up = xm @ W['gate'].T, xm @ W['up'].T
            act = self.silu(gt) * up
            x2 = x1 + act @ W['down'].T
            saved.append(dict(x=x, xn=xn, r1=r1, iq=iq, iv=iv, Qr=Qr, Ke=Ke, Ve=Ve, P=P, x1=x1, xm=xm, r2=r2, gt=gt, up=up))
            x = x2
        sel = (tgt >= 0).nonzero().flatten()
        xf, rf = self.rms(x[sel], self.nf)                      # final norm only on rows that carry a loss
        logits = xf @ self.E.T
        y = tgt[sel]
        p = torch.softmax(logits, -1)
        loss = -(p[torch.arange(len(sel)), y].log()).sum()
        if not want_grads: return loss, len(sel), None
        gl = p.clone(); gl[torch.arange(len(sel)), y] -= 1.0      # d(sum CE)/d logits
        if getattr(self, 'DBG', None) is not None: self.DBG.append(dict(p=p, xf=xf))
        gx = torch.zeros_like(x); gx[sel] = self.rms_bwd(gl @ self.E, self.nf, rf)
        grads = [None] * len(self.W)
        for li in reversed(range(len(self.W))):
            W, S = self.W[li], saved[li]; Aq, Bq, Av, Bv = theta[li]
            # MLP
            gact = gx @ W['down']
            ggt, gup = gact * S['up'] * self.silu_d(S['gt']), gact * self.silu(S['gt'])
            gxm = ggt @ W['gate'] + gup @ W['up']
            gx1 = gx + self.rms_bwd(gxm, W['n2'], S['r2'])
            # attention
            gatt = (gx1 @ W['o']).view(T, self.NH, self.HD).transpose(0, 1)
            gP = gatt @ S['Ve'].transpose(-1, -2); gVe = S['P'].transpose(-1, -2) @ gatt
            gS = S['P'] * (gP - (S['P'] * gP).sum(-1, keepdim=True)) / math.sqrt(self.HD)
            gQr = gS @ S['Ke']; gKe = gS.transpose(-1, -2) @ S['Qr']
            gKr = gKe.view(self.KV, self.G, T, self.HD).sum(1); gV = gVe.view(self.KV, self.G, T, self.HD).sum(1)
            gQ = gQr * cos + rot_half_T(gQr * sin); gK = gKr * cos + rot_half_T(gKr * sin)
            g_q = gQ.transpose(0, 1).reshape(T, -1); g_k = gK.transpose(0, 1).reshape(T, -1); g_v = gV.transpose(0, 1).reshape(T, -1)
            gBq = (g_q.T @ S['iq']) * scale; gBv = (g_v.T @ S['iv']) * scale
            giq, giv = (g_q @ Bq) * scale, (g_v @ Bv) * scale
            gAq, gAv = giq.T @ S['xn'], giv.T @ S['xn']
            grads[li] = (gAq, gBq, gAv, gBv)
            if getattr(self, 'DBG', None) is not None: self.DBG.append(dict(li=li, gx=gx, gact=gact, ggt=ggt, gx1=gx1, gS=gS, g_q=g_q, g_v=g_v, gBq=gBq, gAq=gAq, giq=giq))
            gxn = g_q @ W['q'] + g_k @ W['k'] + g_v @ W['v'] + giq @ Aq + giv @ Av
            gx = gx1 + self.rms_bwd(gxn, W['n1'], S['r1'])
        return loss, len(sel), grads

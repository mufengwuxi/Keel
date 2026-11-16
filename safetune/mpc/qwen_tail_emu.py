"""Fixed-point emulation of the 2PC tail: every secret intermediate is rounded to 2^-16 (local truncation lands within
one unit), and the nonlinear operators are replaced by the ones the 2PC version will use:
SiLU = x/2 + R(x^2/64) on |x|<8, ReLU outside (degree-10 fit); softmax with a max subtraction and exp(x)=E6(x/128)^128;
reciprocal and rsqrt exact up to rounding (their 2PC versions reach ~1e-4 relative error, VeilTune Appendix B)."""
import json, math, torch
from qwen_tail import QwenTail
F = 16
fit = json.load(open('/root/autodl-tmp/safetune/mpc/silu_fit.json'))['c8.0_deg10']
R, S = torch.tensor(fit['R'], dtype=torch.float64), torch.tensor(fit['S'], dtype=torch.float64)
def q(x): return torch.round(x * 2 ** F) / 2 ** F
def horner(c, u):
    y = torch.zeros_like(u) + c[-1]
    for a in reversed(c[:-1].tolist()): y = q(y * u + a)
    return y
class QwenTailEmu(QwenTail):
    def silu(self, g):
        u = q(q(g * g) / 64); inside = (g.abs() < 8).to(g.dtype)
        return q(g / 2 + inside * horner(R.to(g.device), u) + (1 - inside) * g.abs() / 2)
    def silu_d(self, g):
        u = q(q(g * g) / 64); inside = (g.abs() < 8).to(g.dtype)
        return q(0.5 + inside * q(g * horner(S.to(g.device), u)) + (1 - inside) * torch.sign(g) / 2)
    def softmax(self, s):
        s = q(s); m = s.max(-1, keepdim=True).values
        x = (s - m).clamp(min=-400)
        e = q(1 + x / 128 * (1 + x / 256 * (1 + x / 384 * (1 + x / 512 * (1 + x / 640 * (1 + x / 768))))))   # E6(x/128), nested
        for _ in range(7): e = q(e * e)
        e = torch.where(torch.isfinite(s), e, torch.zeros_like(e))       # causal entries: multiplied by a public 0
        return q(e * q(1 / e.sum(-1, keepdim=True)))
    def rms(self, x, w):
        r = q((q(x.pow(2)).mean(-1, keepdim=True) + self.eps).rsqrt()); n = q(x * r)
        return q(n * w), (n, r)

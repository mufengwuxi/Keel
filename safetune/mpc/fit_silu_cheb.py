"""Chebyshev form of the SiLU polynomials (t = 2u - 1 in [-1,1], Clenshaw): same accuracy as the monomial fit but
all intermediate values stay O(1), which keeps 2PC local truncation failures negligible."""
import json, numpy as np
from numpy.polynomial import chebyshev as C
silu = lambda x: x / (1 + np.exp(-x)); dsilu = lambda x: (s := 1 / (1 + np.exp(-x))) * (1 + x * (1 - s))
c = 8.0; t = np.cos(np.linspace(0, np.pi, 40001)); u = (t + 1) / 2; x = np.sqrt(u) * c
E = silu(x) - x / 2; Sx = np.where(x > 1e-9, (dsilu(x) - 0.5) / np.where(x > 1e-9, x, 1), 0.25)
R = C.chebfit(t, E, 10); S = C.chebfit(t, Sx, 9)
def clenshaw(cf, t):
    b1 = np.zeros_like(t); b2 = np.zeros_like(t); mx = 0
    for k in range(len(cf) - 1, 0, -1):
        b1, b2 = cf[k] + 2 * t * b1 - b2, b1; mx = max(mx, np.abs(b1).max())
    return cf[0] + t * b1 - b2, mx
xs = np.linspace(-24, 24, 200001); us = np.minimum(xs ** 2 / c ** 2, 1); ts = 2 * us - 1; inside = np.abs(xs) < c
Rv, mR = clenshaw(R, ts); Sv, mS = clenshaw(S, ts)
ap = xs / 2 + np.where(inside, Rv, np.abs(xs) / 2); dap = 0.5 + np.where(inside, xs * Sv, np.sign(xs) / 2)
print(json.dumps(dict(err=float(np.abs(ap - silu(xs)).max()), derr=float(np.abs(dap - dsilu(xs)).max()), max_clenshaw=[float(mR), float(mS)],
                      R=[round(v, 5) for v in R], S=[round(v, 5) for v in S])))
json.dump(dict(R=R.tolist(), S=S.tolist(), c=c), open('silu_cheb.json', 'w'))

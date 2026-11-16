"""SiLU for 2PC, in the same shape as VeilTune's GELU operator: silu(x) = x/2 + E(x) with E even, E -> |x|/2 for
|x| >= c; on |x| < c, E(x) ~ R(u) and silu'(x) - 1/2 ~ x S(u), u = x^2/c^2. Fit R, S (least squares on a Chebyshev-like
grid, then report max errors), and measure the range of the gate pre-activations of the secure blocks."""
import sys, json, numpy as np, torch
sys.path.insert(0, '/root/autodl-tmp/safetune')
silu = lambda x: x / (1 + np.exp(-x)); dsilu = lambda x: (s := 1 / (1 + np.exp(-x))) * (1 + x * (1 - s))
out = {}
for c in [6.0, 8.0, 10.0]:
    x = np.cos(np.linspace(0, np.pi, 20001)) * c; u = x ** 2 / c ** 2
    E = silu(x) - x / 2; Sx = np.where(np.abs(x) > 1e-9, (dsilu(x) - 0.5) / np.where(np.abs(x) > 1e-9, x, 1), 0.25)
    for deg in [6, 8, 10]:
        R = np.polynomial.polynomial.polyfit(u, E, deg); S = np.polynomial.polynomial.polyfit(u, Sx, deg - 1)
        xs = np.linspace(-3 * c, 3 * c, 200001); us = np.minimum(xs ** 2 / c ** 2, 1)
        inside = np.abs(xs) < c
        approx = xs / 2 + np.where(inside, np.polynomial.polynomial.polyval(us, R), np.abs(xs) / 2)
        dapprox = 0.5 + np.where(inside, xs * np.polynomial.polynomial.polyval(us, S), np.sign(xs) / 2)
        out[f'c{c}_deg{deg}'] = dict(err=float(np.abs(approx - silu(xs)).max()), derr=float(np.abs(dapprox - dsilu(xs)).max()), R=R.tolist(), S=S.tolist())
best = {k: (v['err'], v['derr']) for k, v in out.items()}
print(json.dumps(best, indent=0))
json.dump(out, open('silu_fit.json', 'w'))

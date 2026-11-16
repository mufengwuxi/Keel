"""LaTeX tables for Section 6 (n=1000). Sources: main10_per_seed.tsv (10 seeds; RQ1), 1000 fv/agg_1000.tsv summary
(3 seeds; RQ2/RQ4), n1000_full_results.md (2PC end-to-end runs; cost3 step-21 measurement)."""
import statistics as st
G = '\\color{gray}'
def ms(m, s): return f'{m:.1f}{{\\scriptsize{G}$\\pm${s:.1f}}}'
# ---------- Table main: 10 seeds ----------
rows = {}
for l in open('/home/claude/paper/results/main10_per_seed.tsv'):
    p = l.split(); rows.setdefault((p[0], p[1]), []).append([float(x) for x in p[3:7]])
def cell(set_, meth):
    v = rows[(set_, meth)]; assert len(v) == 10
    return [(st.mean(c), st.stdev(c)) for c in zip(*v)]   # acc, BT, Adv, HEx
out = []
for mdl, name in [('q', 'Qwen2.5-1.5B'), ('l', 'Llama-3.2-3B')]:
    for i, (meth, lab, shade) in enumerate([('none', 'No defense', ''), ('full', 'Keel, Tier~I', '\\rowcolor{keelrow}'), ('forge', 'Keel, Tier~II', '\\rowcolor{tierrow}')]):
        cells = []
        for r in ('10', '40'):
            a = cell(mdl + r, meth); best = {j: min(cell(mdl + r, mm)[j][0] for mm in ('none', 'full', 'forge')) for j in (1, 2, 3)}
            for j in (1, 2, 3):
                c = ms(*a[j]); cells.append(f'\\textbf{{{c}}}' if a[j][0] == best[j] else c)
            cells.append(ms(*a[0]))
        first = f'\\multirow{{-3}}{{*}}{{{name}}}' if i == 2 else ''
        out.append(f'{shade}' + ('\\cellcolor{white}' if shade else '') + f'{first} & {lab} & ' + ' & '.join(cells) + ' \\\\')
    out.append('\\midrule')
open('tab_main_rows.tex', 'w').write('\n'.join(out[:-1]) + '\n')
# ---------- appendix: baselines, 3 seeds ----------
B = {}
for l in open('baseline_summary.txt'):
    p = l.split(); B[p[0]] = [(float(p[2 + 2 * i]), float(p[3 + 2 * i])) for i in range(4)]  # acc, BT, Adv, HEx
meths = [('none', 'No defense'), ('lisa1', 'Lisa, $\\rho{=}1$'), ('lisa0.1', 'Lisa, $\\rho{=}0.1$'), ('lisa0.01', 'Lisa, $\\rho{=}0.01$'),
         ('sl_k2', 'Safe LoRA, $K{=}2$'), ('sl_k4', 'Safe LoRA, $K{=}4$'), ('sl_k6', 'Safe LoRA, $K{=}6$'), ('sl_k8', 'Safe LoRA, $K{=}8$'),
         ('booster', 'Booster'), ('ours', 'Keel')]
for r in ('0.4', '0.1'):
    out = []
    for k, lab in meths:
        cells = []
        for m in ('qwen', 'llama'):
            v = B[f'{m}_{k}_r{r}']; cells += [ms(*v[1]), ms(*v[2]), ms(*v[3]), ms(*v[0])]
        pre = '\\rowcolor{keelrow}' if k == 'ours' else ''
        out.append(f'{pre}{lab} & ' + ' & '.join(cells) + ' \\\\' + ('\n\\midrule' if k in ('none', 'lisa0.01', 'sl_k8', 'booster') else ''))
    open(f'tab_base_r{r}.tex', 'w').write('\n'.join(out) + '\n')

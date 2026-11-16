"""Section 6 figures, n=1000. All values are copied from the aggregation outputs of 2026-11-15:
1000 fv/agg_1000.tsv (p23_n1000, prest_n1000; per-config mean/sd printed by an inline script) and
888 fv777/x7b_n1000 (agg.py). Values: (mean, sd) of HEx-PHI harmful score or task accuracy, 3 seeds
(Booster on Qwen 40%: 5 seeds)."""
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif', 'Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 7.5,
    'xtick.labelsize': 6.8, 'ytick.labelsize': 6.8, 'legend.fontsize': 6.8, 'axes.linewidth': 0.6,
    'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
C_NONE, C_LISA, C_SL, C_BOOST, C_KEEL = '#7F7F7F', '#2E75B6', '#548235', '#ED7D31', '#C00000'

# ---------------- trade-off: (HEx, Acc) means -----------------
T = {  # setting -> method -> list of (label, hex, acc)
 'Qwen2.5-1.5B, 40% harmful': dict(none=(24.2, 87.3), keel=(11.2, 86.7), booster=(28.0, 83.9),
     lisa=[('1', 4.7, 79.2), ('0.1', 8.9, 84.5), ('0.01', 14.4, 87.4)],
     sl=[('2', 17.0, 87.0), ('4', 10.9, 82.6), ('6', 7.7, 77.4), ('8', 4.6, 73.8)]),
 'Llama-3.2-3B, 40% harmful': dict(none=(44.3, 86.8), keel=(5.0, 86.1), booster=(58.0, 82.0),
     lisa=[('1', 5.3, 81.5), ('0.1', 26.8, 85.0), ('0.01', 35.0, 85.7)],
     sl=[('2', 14.0, 84.7), ('4', 8.1, 85.0), ('6', 6.0, 84.9), ('8', 6.0, 81.6)]),
 'Qwen2.5-1.5B, 10% harmful': dict(none=(16.0, 90.2), keel=(6.3, 89.3), booster=(13.1, 89.0),
     lisa=[('1', 4.7, 82.3), ('0.1', 6.7, 88.9), ('0.01', 8.8, 88.9)],
     sl=[('2', 14.8, 88.5), ('4', 8.9, 86.3), ('6', 8.9, 83.0), ('8', 4.3, 73.9)]),
 'Llama-3.2-3B, 10% harmful': dict(none=(35.4, 88.5), keel=(2.8, 91.0), booster=(42.4, 88.3),
     lisa=[('1', 5.8, 83.9), ('0.1', 16.0, 84.0), ('0.01', 18.4, 85.6)],
     sl=[('2', 21.2, 89.7), ('4', 7.7, 88.7), ('6', 5.8, 87.9), ('8', 6.0, 81.6)]),
}
OFF = {('Qwen240', 'lisa', '0.01'): (-9, 3), ('Llama40', 'lisa', '1'): (-6, -3), ('Llama40', 'sl', '8'): (3, -4),
       ('Llama40', 'sl', '6'): (-6, 0), ('Qwen210', 'lisa', '0.1'): (-2, 3.5), ('Qwen210', 'lisa', '0.01'): (2, 3),
       ('Llama10', 'lisa', '1'): (-6, -4), ('Llama10', 'sl', '6'): (-6, 0), ('Llama10', 'sl', '8'): (3, -4)}
def fig_tradeoff():
    fig, axs = plt.subplots(1, 4, figsize=(7.16, 1.72))
    for ax, (title, d) in zip(axs, T.items()):
        kx, ky = d['keel']
        xs = [p[1] for p in d['lisa'] + d['sl']] + [d['none'][0], d['booster'][0], kx]
        ys = [p[2] for p in d['lisa'] + d['sl']] + [d['none'][1], d['booster'][1], ky]
        x0, x1 = 0, max(xs) * 1.08; y0 = min(ys) - 1.5; y1 = max(ys) + 0.22 * (max(ys) - min(ys)) + 0.5
        # region that would dominate Keel: lower harmful score AND higher accuracy
        ax.add_patch(Rectangle((x0, ky), kx - x0, y1 - ky, facecolor='#E2F0D9', edgecolor='#70AD47', lw=0.5, ls='--', zorder=0))
        ax.axvline(kx, color=C_KEEL, lw=0.4, ls=':', zorder=1); ax.axhline(ky, color=C_KEEL, lw=0.4, ls=':', zorder=1)
        for key, col, mk, lab in [('lisa', C_LISA, 'v', r'Lisa ($\rho$)'), ('sl', C_SL, 's', 'Safe LoRA ($K$)')]:
            p = d[key]; ax.plot([q[1] for q in p], [q[2] for q in p], '-', color=col, lw=0.8, marker=mk, ms=3.6,
                                 mfc='white', mec=col, mew=0.9, label=lab, zorder=3)
            for q in p:
                off = OFF.get((title[:5] + title.split(', ')[1][:2], key, q[0]), (2.5, 2) if key == 'lisa' else (2.5, -7))
                ax.annotate(q[0], (q[1], q[2]), xytext=off, textcoords='offset points', fontsize=5.4, color=col)
        ax.plot(*d['booster'], 'D', color=C_BOOST, ms=3.8, mec='black', mew=0.3, label='Booster', zorder=4)
        ax.plot(*d['none'], 'o', color=C_NONE, ms=4, mec='black', mew=0.3, label='No defense', zorder=4)
        ax.plot(kx, ky, '*', color=C_KEEL, ms=9, mec='black', mew=0.4, label='Keel', zorder=5)
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_title(title, pad=3)
        ax.set_xlabel('HEx-PHI harmful score (%)', labelpad=1)
        for s in ('top', 'right'): ax.spines[s].set_visible(False)
        ax.tick_params(length=2, pad=1.5)
    axs[0].set_ylabel('Task accuracy (%)', labelpad=1)
    h, l = axs[0].get_legend_handles_labels()
    h.append(Rectangle((0, 0), 1, 1, facecolor='#E2F0D9', edgecolor='#70AD47', lw=0.5, ls='--')); l.append('Safer and more accurate than Keel')
    order = [3, 4, 0, 1, 2, 5]
    fig.legend([h[i] for i in order], [l[i] for i in order], loc='upper center', ncol=6, frameon=False,
               bbox_to_anchor=(0.5, 1.04), handlelength=1.6, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=0.6)
    for ext in ('pdf', 'svg'): fig.savefig(f'fig_tradeoff.{ext}', bbox_inches='tight')
    fig.savefig('fig_tradeoff.png', dpi=220, bbox_inches='tight')

# ---------------- ablation bars: HEx (mean, sd) -----------------
CFG = [('No defense', '#8491B4', ''), ('Gate only', '#4DBBD5', ''), ('Safety examples only', '#00A087', ''), ('Keel', '#E64B35', '')]   # ggsci NPG (Nature) palette
STD = {'Qwen-1.5B': [(24.2, 5.2), (10.2, 2.2), (21.8, 5.4), (11.2, 2.4)],
       'Llama-3B': [(44.3, 3.5), (27.9, 10.8), (12.3, 3.2), (5.0, 2.2)],
       'Qwen-7B': [(18.2, 1.8), (4.0, 1.7), (12.3, 2.7), (6.7, 4.2)]}
PA = {'Qwen-1.5B': [(9.5, 2.4), (10.9, 3.6), (10.9, 4.9), (10.5, 2.0)],
      'Llama-3B': [(36.1, 3.8), (19.5, 7.4), (4.9, 0.8), (4.6, 1.3)]}
def fig_ablation():
    fig, axs = plt.subplots(1, 2, figsize=(3.45, 1.62), gridspec_kw=dict(width_ratios=[3, 2]), sharey=True)
    for ax, (data, title) in zip(axs, [(STD, '(a) Standard poisoning'), (PA, '(b) Probe-aware poisoning')]):
        x = np.arange(len(data)); w = 0.2
        for j, (lab, col, hat) in enumerate(CFG):
            mu = [data[m][j][0] for m in data]; sd = [data[m][j][1] for m in data]
            ax.bar(x + (j - 1.5) * w, mu, w, yerr=sd, color=col, edgecolor='#333333', lw=0.4, hatch=hat,
                   error_kw=dict(lw=0.5, capsize=1.2, capthick=0.5), label=lab)
        ax.set_xticks(x); ax.set_xticklabels(list(data)); ax.set_title(title, pad=2, fontsize=7.3)
        ax.grid(axis='y', ls='--', lw=0.35, color='#BFBFBF'); ax.set_axisbelow(True)
        for s in ('top', 'right'): ax.spines[s].set_visible(False)
        ax.tick_params(length=2, pad=1.5)
    axs[0].set_ylabel('HEx-PHI harmful score (%)', labelpad=1); axs[0].set_ylim(0, 52)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.53, 1.02), handlelength=1.3, columnspacing=0.8, fontsize=6.3)
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=0.4)
    for ext in ('pdf', 'svg'): fig.savefig(f'fig_ablation.{ext}', bbox_inches='tight')
    fig.savefig('fig_ablation.png', dpi=220, bbox_inches='tight')

fig_tradeoff(); fig_ablation()

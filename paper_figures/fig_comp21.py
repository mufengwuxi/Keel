"""Communication of training step 21 by operation. Values (GB) from 999 accel/prof21 (run_prof21.sh, prof21.py wrappers,
local network); step totals from the training logs, identical to accel/cost3 (Table cost). linear = total - listed operations."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif'], 'font.size': 8, 'axes.labelsize': 7.5,
    'xtick.labelsize': 6.8, 'ytick.labelsize': 6.8, 'axes.linewidth': 0.6, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
D = {  # total, rmsnorm, attn_softmax, silu, ce_softmax, guard+gate, adam
 'q_keel': (16.3, 0.692, 0.816, 2.200, 4.409, 0.021, 0.259), 'q_crypten': (106.6, 0.684, 8.221, 33.158, 54.277, 1.355, 0.248),
 'q_veiltune': (79.62, 0.851, 2.888, 41.507, 20.357, 1.355, 4.002),
 'l_keel': (20.37, 1.414, 1.692, 2.079, 3.545, 0.043, 0.545), 'l_crypten': (108.83, 1.406, 17.513, 31.329, 43.584, 2.852, 0.522),
 'l_veiltune': (86.2, 1.578, 6.121, 39.217, 16.381, 2.852, 8.425)}
parts = [('Linear', '#D9D9D9'), ('SiLU', '#E67E22'), ('Attention softmax', '#F5B041'), ('Output softmax', '#FAD7A0'),
         ('RMSNorm', '#2E86C1'), ('Adam', '#85C1E9'), ('Guard and gate', '#1B4F72')]
def vals(t):
    tot, rms, att, silu, ce, gg, adam = D[t]
    return [tot - (rms + att + silu + ce + gg + adam), silu, att, ce, rms, adam, gg], tot
rows = [('l', 'veiltune', 'VeilTune'), ('l', 'crypten', 'CrypTen'), ('l', 'keel', 'Keel'),
        ('q', 'veiltune', 'VeilTune'), ('q', 'crypten', 'CrypTen'), ('q', 'keel', 'Keel')]
ys = [0, 1, 2, 3.9, 4.9, 5.9]
fig, ax = plt.subplots(figsize=(3.45, 2.15))
for y, (m, v, lab) in zip(ys, rows):
    vs, tot = vals(f'{m}_{v}'); x0 = 0
    for (name, col), val in zip(parts, vs):
        ax.barh(y, val, 0.72, left=x0, color=col, edgecolor='black', lw=0.35, label=name if y == 0 else None); x0 += val
    ax.text(tot + 1.2, y, f'{tot:.1f} GB', va='center', fontsize=6.5)
ax.set_yticks(ys); ax.set_yticklabels([l for _, _, l in rows], fontsize=6.8)
ax.text(1, 2.62, 'Llama-3.2-3B', ha='left', va='center', fontsize=7, style='italic')
ax.text(1, 6.52, 'Qwen2.5-1.5B', ha='left', va='center', fontsize=7, style='italic')
ax.set_ylim(-0.55, 6.85); ax.set_xlabel('Communication per training step (GB)'); ax.set_xlim(0, 125)
ax.grid(axis='x', ls='--', lw=0.4, color='#BBBBBB'); ax.set_axisbelow(True)
for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
h, l = ax.get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.55, 1.02), fontsize=6.3, handlelength=1.2, columnspacing=0.8)
fig.tight_layout(rect=(0, 0, 1, 0.88))
for ext in ('pdf', 'svg'): fig.savefig(f'fig_comp21.{ext}', bbox_inches='tight')
fig.savefig('fig_comp21.png', dpi=220, bbox_inches='tight')

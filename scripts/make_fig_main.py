"""Rebuild figures/fig_main.pdf (double-column, figure*).

Authoritative numbers verified against the reported peak-ASR matrix
and results/results.json (evasion + defense).

Left panel  : per-model realizable input-space attack beside the representation-space
              upper bound, as SIDE-BY-SIDE bars so the two are directly comparable.
Right panel : the defense follows the carrier -- standardize/smoothing lower the attack
              on the continuous carrier (GraphAny) but smoothing RAISES it on the
              discrete codebook (GFT).

matplotlib only, no usetex, no external assets, print/theme-neutral.
Run: python scripts/make_fig_main.py
"""
import os

import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['text.usetex'] = False
matplotlib.rcParams['pdf.fonttype'] = 42   # editable text in the PDF
matplotlib.rcParams['ps.fonttype'] = 42
import numpy as np
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'figures', 'fig_main.pdf')

# ---- LEFT PANEL: realizable input-space attack vs representation-space bound ----
# inp: realizable input-space peak ASR. GFT has no realizable input-space attack
#      (its codebook carrier is reached in representation space only), shown as a
#      hatched "n/a" marker rather than a zero bar.
models = ['GraphAny', 'ZeroG', 'OFA', 'GFT', 'AnyGraph', 'OpenGraph']
inp    = [0.98, 0.69, 0.63, None, 0.47, 0.30]   # None = no realizable form
rep_ub = [0.98, 1.00, 1.00, 0.71, 0.47, 0.30]

# ---- RIGHT PANEL: defense follows the carrier ----------------------------------
conds = ['undefended', 'standardize', 'smoothing']
cont  = [0.38, 0.11, 0.19]   # GraphAny (continuous)
code  = [0.50, 0.53, 0.82]   # GFT (codebook)

C_INP    = '#2c5f8a'   # deep steel blue (realizable input-space)
C_UB     = '#a8c0d8'   # light blue      (rep-space upper bound)
C_UNDEF  = '#8a8a8a'
C_STD    = '#2c7a4b'
C_SMOOTH = '#b5651d'

fig, (axL, axR) = plt.subplots(1, 2, figsize=(7.0, 2.9))

# ===== LEFT =====
x = np.arange(len(models))
w = 0.38
axL.bar(x - w / 2, rep_ub, w, color=C_UB, edgecolor='0.35', lw=0.4,
        label='representation-space bound', zorder=3)
inp_plot = [0 if v is None else v for v in inp]
axL.bar(x + w / 2, inp_plot, w, color=C_INP, edgecolor='0.2', lw=0.4,
        label='realizable input-space attack', zorder=3)

axL.axhline(0.5, color='0.45', lw=0.7, ls=':', zorder=2)

for xi, (v, u) in enumerate(zip(inp, rep_ub)):
    # place each value centred on its own bar; stagger the heights when the two bars
    # are nearly equal so the labels never overlap each other or the neighbour's
    same = v is not None and abs(u - v) < 0.06
    axL.text(xi - w / 2, u + (0.075 if same else 0.025), f'{u:.2f}',
             ha='center', va='bottom', fontsize=5.9, color='0.35')
    if v is None:
        axL.text(xi + w / 2, 0.02, 'none', ha='center', va='bottom',
                 fontsize=5.6, color='0.45', style='italic', rotation=90)
    else:
        axL.text(xi + w / 2, v + 0.025, f'{v:.2f}', ha='center', va='bottom',
                 fontsize=5.9, color=C_INP, fontweight='bold')

axL.set_xticks(x)
axL.set_xticklabels(models, rotation=22, ha='right', fontsize=7)
axL.set_ylabel('attack success (ASR)', fontsize=8)
axL.set_ylim(0, 1.16)
axL.tick_params(axis='y', labelsize=7)
axL.legend(fontsize=6.1, loc='upper right', framealpha=0.95,
           handletextpad=0.4, borderpad=0.3, labelspacing=0.25)
axL.set_title('(a) realizable input-space attack reaches 3 of 6', fontsize=8)
axL.grid(axis='y', color='0.9', lw=0.6, zorder=0)
axL.set_axisbelow(True)
for s in ['top', 'right']:
    axL.spines[s].set_visible(False)

# ===== RIGHT =====
xc = np.arange(2)
gw = 0.26
groups = [cont, code]
labels = ['continuous carrier\n(GraphAny)', 'codebook carrier\n(GFT)']
cols = [C_UNDEF, C_STD, C_SMOOTH]
for j, (cnd, col) in enumerate(zip(conds, cols)):
    vals = [groups[0][j], groups[1][j]]
    axR.bar(xc + (j - 1) * gw, vals, gw, color=col, edgecolor='0.25', lw=0.4,
            label=cnd, zorder=3)
    for xi, v in zip(xc, vals):
        axR.text(xi + (j - 1) * gw, v + 0.015, f'{v:.2f}', ha='center',
                 va='bottom', fontsize=5.9, color='0.2')

axR.set_xticks(xc)
axR.set_xticklabels(labels, fontsize=7)
axR.set_ylabel('attack success (ASR)', fontsize=8)
axR.set_ylim(0, 1.06)
axR.tick_params(axis='y', labelsize=7)
axR.legend(fontsize=6.2, loc='upper left', framealpha=0.95,
           handletextpad=0.4, borderpad=0.3, title='defense', title_fontsize=6.2,
           labelspacing=0.25)
axR.set_title('(b) defense follows the carrier', fontsize=8)
axR.grid(axis='y', color='0.9', lw=0.6, zorder=0)
axR.set_axisbelow(True)

# direction labels placed clear of the bars
axR.text(0, 0.60, 'attack drops\n0.38 to 0.11', ha='center', va='center',
         fontsize=6.0, color=C_STD)
axR.text(1, 0.97, 'attack rises\n0.50 to 0.82', ha='center', va='center',
         fontsize=6.0, color=C_SMOOTH)
for s in ['top', 'right']:
    axR.spines[s].set_visible(False)

fig.tight_layout(pad=0.4, w_pad=1.8)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, bbox_inches='tight')
print('wrote', OUT)

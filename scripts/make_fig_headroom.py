"""Rebuild figures/fig_headroom.pdf (single column).

Reachability against clean-accuracy headroom across twenty-nine cells and six models.
Each point is one model on one dataset. Headroom is reproduced clean accuracy minus
chance; reachability is the largest mean-over-seed attack success in that cell. The
trend line is the pooled fit and the dotted line marks the reachable threshold at one
half. Points from results/kappa.json.

matplotlib only, no usetex, no external assets, print/theme-neutral.
Run: python scripts/make_fig_headroom.py
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['text.usetex'] = False
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, 'results', 'kappa.json')
OUT = os.path.join(REPO, 'figures', 'fig_headroom.pdf')

cells = json.load(open(SRC))

# fixed model order and hues (categorical, assigned in order, never cycled)
ORDER = ['GraphAny', 'ZeroG', 'OFA', 'GFT', 'AnyGraph', 'OpenGraph']
COL = {'GraphAny': '#2a78d6', 'ZeroG': '#008300', 'OFA': '#e87ba4',
       'GFT': '#eda100', 'AnyGraph': '#1baf7a', 'OpenGraph': '#eb6834'}
MK = {'GraphAny': 'o', 'ZeroG': 's', 'OFA': '^', 'GFT': 'D',
      'AnyGraph': 'v', 'OpenGraph': 'P'}

h = np.array([c['headroom'] for c in cells])
a = np.array([c['best_asr'] for c in cells])
rho, p = spearmanr(h, a)

fig, ax = plt.subplots(figsize=(3.4, 2.9))

# reachable threshold
ax.axhline(0.5, color='0.55', lw=0.7, ls=':', zorder=1)
ax.text(0.985, 0.515, 'reachable', ha='right', va='bottom', fontsize=5.8,
        color='0.45', style='italic')

# pooled trend line
b, m0 = np.polyfit(h, a, 1), None
xs = np.linspace(h.min() - 0.03, h.max() + 0.03, 50)
ax.plot(xs, np.polyval(b, xs), color='0.35', lw=1.2, zorder=2)

for mdl in ORDER:
    hs = [c['headroom'] for c in cells if c['model'] == mdl]
    as_ = [c['best_asr'] for c in cells if c['model'] == mdl]
    if not hs:
        continue
    ax.scatter(hs, as_, s=26, marker=MK[mdl], c=COL[mdl], edgecolor='0.25',
               lw=0.45, alpha=0.95, zorder=4, label=f'{mdl} ({len(hs)})')

ax.set_xlim(-0.02, 1.0)
ax.set_ylim(-0.03, 1.08)
ax.set_xlabel('clean-accuracy headroom  (accuracy $-$ chance)', fontsize=8)
ax.set_ylabel('best attack success (ASR)', fontsize=8)
ax.tick_params(labelsize=7)
ax.grid(color='0.92', lw=0.6, zorder=0)
ax.set_axisbelow(True)

# the correlation, stated where it cannot collide with points
ax.text(0.03, 0.06, f'Spearman ${rho:.2f}$,  $N{{=}}{len(cells)}$,  $p={p:.3f}$',
        fontsize=6.6, color='0.2',
        bbox=dict(boxstyle='round,pad=0.32', fc='white', ec='0.8', lw=0.6))

# legend outside the data area, one row of entries below the axes
ax.legend(fontsize=5.7, loc='upper center', bbox_to_anchor=(0.5, -0.24),
          ncol=3, framealpha=0.95, handletextpad=0.3, borderpad=0.3,
          columnspacing=0.9, labelspacing=0.28)

for s in ['top', 'right']:
    ax.spines[s].set_visible(False)

fig.tight_layout(pad=0.3)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, bbox_inches='tight')
print('wrote', OUT)
print(f'N={len(cells)}  Spearman={rho:.3f}  p={p:.4f}')

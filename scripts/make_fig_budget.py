"""Build figures/fig_budget.pdf (single-column width).

The standard attack-success-vs-budget figure of the graph-attack literature.
One solid curve per representative model/carrier, its equal-budget RANDOM
control as a matched-colour dashed line.

Budget units differ across carriers (L-inf eps, L0 entries/node, codebook flip
budget, edge-flip fraction), so each curve is drawn against its own budget
NORMALISED to the fraction of that sweep's maximum. The legend states the raw
budget range per curve. All ASR numbers are read from results/results.json.

  GraphAny feature (L-inf), Cora : eps {0.05,0.1,0.2}  -> 0.786,0.868,0.883
                          random  :                       ~0.033 (flat)
  GraphAny feature-L0,     Cora  : L0  {5,10,25,50}    -> 0.520,0.729,0.868,0.898
                          random  :                       ~0.02-0.05
  GFT codebook-flip,       Cora  : budget {1,2,4}      -> 0.092,0.227,0.495
                          random  : negligible (flip_rate_random 0.03-0.12) ~0.02
  OpenGraph spectral-edge, Cora  : {5,10,20%}          -> 0.015,0.021,0.037
                random-edge      :                       0.003,0.017,0.058

matplotlib only, no usetex, no external assets, print/theme-neutral.
Run: python scratch/make_fig_budget.py
"""
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['text.usetex'] = False
matplotlib.rcParams['pdf.fonttype'] = 42   # editable text in the PDF
matplotlib.rcParams['ps.fonttype'] = 42
import os
import numpy as np
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT  = ROOT + '/figures/fig_budget.pdf'

# ---- curves: (label, raw budgets, attack ASR, random ASR, colour, budget note)
# raw budgets get normalised to fraction of each sweep's max on the x-axis.
curves = [
    ('GraphAny feature (L$\\infty$)',
     [0.05, 0.1, 0.2],
     [0.786, 0.868, 0.883],
     [0.034, 0.033, 0.035],
     '#2c5f8a', r'$\epsilon\in[0.05,0.2]$'),
    ('GraphAny feature (L0)',
     [5, 10, 25, 50],
     [0.520, 0.729, 0.868, 0.898],
     [0.018, 0.018, 0.033, 0.047],
     '#3a8fb7', r'$k\in[5,50]$/node'),
    ('GFT codebook-flip',
     [1, 2, 4],
     [0.092, 0.227, 0.495],
     [0.020, 0.020, 0.020],
     '#b5651d', r'budget$\in[1,4]$'),
    ('OpenGraph spectral-edge',
     [0.05, 0.1, 0.2],
     [0.015, 0.021, 0.037],
     [0.003, 0.017, 0.058],
     '#8a2f2f', r'edge frac $\in[.05,.2]$'),
]

fig, ax = plt.subplots(figsize=(3.4, 2.7))

for label, b, asr, rnd, col, note in curves:
    b = np.asarray(b, float)
    xn = b / b.max()                 # normalised budget in (0, 1]
    ax.plot(xn, asr, '-o', color=col, lw=1.4, ms=3.8, zorder=4,
            label=f'{label}  ({note})')
    ax.plot(xn, rnd, '--', color=col, lw=1.0, alpha=0.55, zorder=3)

# one legend proxy for the dashed random controls
ax.plot([], [], '--', color='0.4', lw=1.0, label='random (equal budget)')

ax.set_xlabel('perturbation budget  (fraction of max per carrier)', fontsize=7.5)
ax.set_ylabel('attack success (ASR)', fontsize=8)
ax.set_xlim(0.0, 1.03)
ax.set_ylim(-0.03, 1.0)
ax.tick_params(labelsize=7)
ax.axhline(0.5, color='0.6', lw=0.8, ls=':', zorder=1)
ax.legend(fontsize=5.2, loc='center right', framealpha=0.9,
          handletextpad=0.4, borderpad=0.3, labelspacing=0.35)
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)

fig.tight_layout(pad=0.3)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, bbox_inches='tight')
print('wrote', OUT)
for label, b, asr, rnd, col, note in curves:
    print(f'  {label:28s} budgets={b} ASR={asr} rand={rnd}')

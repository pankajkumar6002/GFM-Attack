"""Build figures/fig_setup.pdf -- the attack SETUP diagram (Figure 1).

One figure a reviewer can read the whole threat model from: what is perturbed, where the
alignment map sits, that it is inference-time evasion, the three knowledge levels, and the
two transfer modes (cross-domain, cross-model). matplotlib only, theme-neutral.
Run: python scripts/make_fig_setup.py
"""
import os
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['text.usetex'] = False
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

C_IN = '#eaf2fb'; C_PHI = '#d9e9d2'; C_DEC = '#f3e6d0'; C_BAD = '#f6d5d5'
EDGE = '#3a3a3a'


def box(ax, x, y, w, h, text, fc, fs=8, weight='normal'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.012,rounding_size=0.02',
                                fc=fc, ec=EDGE, lw=1.0, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs,
            weight=weight, zorder=3)


def arrow(ax, x0, y0, x1, y1, style='-|>', lw=1.3, color=EDGE, ls='-'):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=12,
                                 lw=lw, color=color, ls=ls, zorder=1,
                                 shrinkA=2, shrinkB=2))


fig, ax = plt.subplots(figsize=(7.1, 1.95))
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')

# ---- main pipeline (top band) ----
yb, h = 0.60, 0.34
box(ax, 0.02, yb, 0.21, h, 'Input graph $x$\n$+\\,\\delta$\n(edit edges, features,\nnode/class text)',
    C_IN, 7, 'bold')
box(ax, 0.30, yb, 0.28, h, 'Alignment map $\\Phi$\none shared space\n(spectral token, text\nemb.,'
    ' codebook, logits)', C_PHI, 7, 'bold')
box(ax, 0.65, yb, 0.15, h, 'Decoder\n$g$', C_DEC, 8, 'bold')
box(ax, 0.86, yb, 0.12, h, 'wrong\n$\\hat y$', C_BAD, 8, 'bold')
arrow(ax, 0.23, yb + h / 2, 0.30, yb + h / 2)
arrow(ax, 0.58, yb + h / 2, 0.65, yb + h / 2)
arrow(ax, 0.80, yb + h / 2, 0.86, yb + h / 2)

# ---- transfer modes (bottom band, compact) ----
ax.text(0.02, 0.40, 'Cross-domain (one model):', fontsize=7, weight='bold', color='#204a87')
box(ax, 0.24, 0.05, 0.11, 0.24, 'craft\nCora', C_IN, 6.4)
box(ax, 0.42, 0.05, 0.12, 0.24, 'hits\nPubMed', C_BAD, 6.4)
arrow(ax, 0.35, 0.17, 0.42, 0.17, ls='--')
ax.text(0.385, 0.31, '$\\Phi$', ha='center', fontsize=7.5, color='#4a7a3a', weight='bold')

ax.text(0.57, 0.40, 'Cross-model (surrogate$\\to$victim):', fontsize=7, weight='bold', color='#204a87')
box(ax, 0.78, 0.05, 0.10, 0.24, 'craft\nZeroG', C_IN, 6.4)
box(ax, 0.95, 0.05, 0.10, 0.24, 'hits\nOFA', C_BAD, 6.4)
arrow(ax, 0.88, 0.17, 0.95, 0.17, ls='--')
ax.text(0.915, 0.31, 'shared $\\Phi$', ha='center', fontsize=6.6, color='#4a7a3a', weight='bold')

ax.set_xlim(0, 1.06)
fig.tight_layout(pad=0.15)
_OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'figures', 'fig_setup.pdf')
os.makedirs(os.path.dirname(_OUT), exist_ok=True)
fig.savefig(_OUT)
print('wrote', _OUT)

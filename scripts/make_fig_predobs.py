"""Rebuild figures/fig_predobs.pdf (single column).

Predicted vs observed representation-space collapse threshold. Predicted is the
structural, attack-curve-free flip-budget value m/(L*||S||) (decoder local Lipschitz
L, clean margin, clean rep-norm). Observed is the measured frac at which directed
attack success crosses 0.5.

Twenty-one cells: nine plain GNNs plus twelve GFM cells across four carriers
(GFT, GraphAny, OpenGraph, OFA), from results/all_lipschitz_cells.json.

matplotlib only, no usetex, no external assets, print/theme-neutral.
Run: python scripts/make_fig_predobs.py
"""
import os
import json
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['text.usetex'] = False
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt

d = json.load(open('results/all_lipschitz_cells.json'))

def xy(cells):
    return [(c['frac_pred'], c['collapse']) for c in cells if c.get('collapse') is not None]

gnn = xy(d['plain_gnn_cells'])
gft = xy(d['gfm_cells']['GFT'])
ga = xy(d['gfm_cells']['GraphAny'])
og = xy(d['gfm_cells']['OpenGraph'])
ofa = xy(d['gfm_cells']['OFA'])

fig, ax = plt.subplots(figsize=(3.3, 3.0))
ax.plot([0, 1], [0, 1], color='0.6', lw=0.9, ls='--', zorder=1, label='predicted = observed')
ax.scatter([p[0] for p in gnn], [p[1] for p in gnn], s=30, c='#9aa0a6',
           edgecolor='0.35', lw=0.5, zorder=3, label='plain GNN (9)')
ax.scatter([p[0] for p in gft], [p[1] for p in gft], s=42, marker='o', c='#3b7dd8',
           edgecolor='0.2', lw=0.6, zorder=4, label='GFT (4)')
ax.scatter([p[0] for p in ga], [p[1] for p in ga], s=42, marker='s', c='#2e8b46',
           edgecolor='0.2', lw=0.6, zorder=4, label='GraphAny (4)')
ax.scatter([p[0] for p in og], [p[1] for p in og], s=54, marker='^', c='#d1495b',
           edgecolor='0.2', lw=0.6, zorder=5, label='OpenGraph (2)')
ax.scatter([p[0] for p in ofa], [p[1] for p in ofa], s=50, marker='D', c='#e0a000',
           edgecolor='0.2', lw=0.6, zorder=5, label='OFA (2)')

ax.set_xlim(0, 1.0)
ax.set_ylim(0, 1.0)
ax.set_xlabel('predicted threshold  $m/(L\\,\\|S\\|)$', fontsize=8)
ax.set_ylabel('observed collapse threshold', fontsize=8)
ax.tick_params(labelsize=7)
ax.text(0.04, 0.93, 'Spearman 0.50,  $N{=}21$', fontsize=7.5)
ax.legend(fontsize=6.1, loc='lower right', framealpha=0.9, handletextpad=0.4,
          borderpad=0.3, labelspacing=0.3)
fig.tight_layout(pad=0.3)
_OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'figures', 'fig_predobs.pdf')
os.makedirs(os.path.dirname(_OUT), exist_ok=True)
fig.savefig(_OUT)
print('wrote', _OUT)
print(f'cells: plainGNN={len(gnn)} GFT={len(gft)} GraphAny={len(ga)} '
      f'OpenGraph={len(og)} OFA={len(ofa)}  total={len(gnn)+len(gft)+len(ga)+len(og)+len(ofa)}')

"""Rebuild figures/fig_causal.pdf (single-column width).

Left panel  : GFT causal localization. Removing the alignment carrier collapses
              the attack (do-operator pin: codes -> clean restores accuracy),
              while a matched-rank RANDOM subspace does not. Mediated fraction
              ~0.75 for the true subspace, ~0 for the placebo.
Right panel : OpenGraph reachability vs clean-accuracy headroom. Three OpenGraph
              points (Cora resists ~0.04, Citeseer ~0.17, PubMed ~0.30) on top of
              the broader 29-cell headroom trend.

Numbers from results/results.json ('causal') and third_party/GFT_REPRO.md;
OpenGraph ASR values are the authoritative Table-1/matrix.tex peaks; headroom
(clean acc) and the 29-cell trend come from scratch/headroom_cells.json +
scratch/headroom_fitline.json.

matplotlib only, no usetex, no external assets, print/theme-neutral.
Run: python scratch/make_fig_causal.py
"""
import json
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['text.usetex'] = False
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
import os
import numpy as np
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT  = ROOT + '/figures/fig_causal.pdf'

# ---- LEFT: GFT causal do-operator (Cora, budget 4) ------------------------
# results.json causal 'codebook-flip' GFT Cora:
#   acc_clean 0.7848, acc_attacked 0.3922, pin codes->clean restores 0.791
#   (GFT_REPRO), random-placebo subspace leaves it attacked (~0.392).
#   mediated fraction true 0.7525, placebo -0.0037.
acc_clean    = 0.785
acc_attacked = 0.392
acc_pin      = 0.791   # do-operator: pin codebook indices to clean
acc_placebo  = 0.392   # matched-rank random subspace: no restore
med_true     = 0.75
med_placebo  = -0.004

# ---- RIGHT: OpenGraph reachability vs headroom ----------------------------
# 3 OpenGraph points -- ASR = authoritative Table-1/matrix.tex peaks.
# headroom (clean acc - chance) from scratch/headroom_cells.json.
og = [('Cora',     0.607, 0.04),
      ('Citeseer', 0.437, 0.17),
      ('PubMed',   0.329, 0.30)]

cells = json.load(open(ROOT + '/scratch/headroom_cells.json'))
fit   = json.load(open(ROOT + '/scratch/headroom_fitline.json'))
# background context = all non-OpenGraph cells (OpenGraph shown authoritatively)
bg_h = [c['headroom']  for c in cells if c['model'] != 'OpenGraph']
bg_a = [c['best_asr']  for c in cells if c['model'] != 'OpenGraph']

C_CLEAN  = '#3a6ea5'
C_ATTK   = '#b5651d'
C_TRUE   = '#2c7a4b'
C_PLAC   = '#b8b8b8'
C_OG     = '#8a2f2f'

fig, (axL, axR) = plt.subplots(1, 2, figsize=(3.5, 2.35))

# ===== LEFT: intervention bars =====
labs = ['clean', 'attack', 'attack\n+pin', 'attack\n+placebo']
vals = [acc_clean, acc_attacked, acc_pin, acc_placebo]
cols = [C_CLEAN, C_ATTK, C_TRUE, C_PLAC]
xb = np.arange(4)
axL.bar(xb, vals, 0.66, color=cols, zorder=3)
for xi, v in zip(xb, vals):
    axL.text(xi, v + 0.015, f'{v:.2f}', ha='center', va='bottom', fontsize=5.6)
axL.axhline(acc_clean, color='0.55', lw=0.7, ls=':', zorder=1)
axL.set_xticks(xb)
axL.set_xticklabels(labs, fontsize=5.4)
axL.set_ylabel('GFT test accuracy', fontsize=7)
axL.set_ylim(0, 0.92)
axL.tick_params(axis='y', labelsize=6)
axL.set_title('(a) alignment carries attack', fontsize=6.8)
axL.text(0.5, 0.10,
         f'mediated frac:\ntrue {med_true:.2f}, placebo ~0',
         transform=axL.transAxes, ha='center', va='bottom', fontsize=5.2,
         color='0.25')
for s in ['top', 'right']:
    axL.spines[s].set_visible(False)

# ===== RIGHT: OpenGraph reachability vs headroom =====
axR.scatter(bg_h, bg_a, s=10, color='0.78', edgecolors='none', zorder=2,
            label='other cells (pooled relation n.s.)')
# connect the three OpenGraph points so the reader sees the within-model ordering
og_h = [h for _, h, _ in og]
og_a = [a for _, _, a in og]
axR.plot(og_h, og_a, color=C_OG, lw=0.9, ls='-', zorder=3, alpha=0.6)
# place each label so ties never overlap: name + headroom + ASR, all three
lab_dx = {'Cora': (-2, 6), 'Citeseer': (0, 8), 'PubMed': (2, -12)}
for name, h, a in og:
    axR.scatter(h, a, s=44, color=C_OG, edgecolors='white', linewidths=0.6,
                zorder=5, label='OpenGraph' if name == 'Cora' else None)
    dx, dy = lab_dx[name]
    axR.annotate(f'{name}\nh={h:.2f}, ASR={a:.2f}', (h, a), fontsize=4.9,
                 ha='center', va='bottom' if dy > 0 else 'top',
                 xytext=(dx, dy), textcoords='offset points', color=C_OG)
axR.set_xlabel('clean-accuracy headroom  (acc $-$ chance)', fontsize=7)
axR.set_ylabel('attack success (ASR)', fontsize=7)
axR.set_xlim(0.13, 0.9)
axR.set_ylim(-0.05, 1.02)
axR.tick_params(labelsize=6)
axR.legend(fontsize=4.7, loc='upper right', framealpha=0.9,
           handletextpad=0.3, borderpad=0.3)
axR.set_title('(b) headroom orders within OpenGraph only', fontsize=6.4)
for s in ['top', 'right']:
    axR.spines[s].set_visible(False)

fig.tight_layout(pad=0.4, w_pad=2.0)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, bbox_inches='tight')
print('wrote', OUT)
print('OpenGraph points (dataset, headroom, ASR):')
for name, h, a in og:
    print(f'  {name:9s} headroom={h:.3f}  ASR={a:.2f}')

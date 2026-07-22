"""Plot predicted vs observed collapse threshold for all decoder-Lipschitz cells.

Reads results/all_lipschitz_cells.json (12 GFM cells across GFT/GraphAny/OpenGraph/OFA
+ 9 plain-GNN cells) and renders the fig:predobs-style scatter: frac_pred (structural
predictor) on x, measured collapse on y, with the y=x diagonal. Writes a PNG locally.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

HERE = os.path.dirname(__file__)
SRC = os.path.join(HERE, "..", "results", "all_lipschitz_cells.json")
OUT = os.path.join(HERE, "..", "results", "lipschitz_predobs.png")

STYLE = {  # model -> (color, marker, filled, label)
    "GFT":       ("#2a78d6", "o", True,  "GFT (4)"),
    "GraphAny":  ("#1a9e1a", "s", True,  "GraphAny (4)"),
    "OpenGraph": ("#d55181", "^", True,  "OpenGraph (2)"),
    "OFA":       ("#e0a000", "D", True,  "OFA (2)"),
    "PlainGNN":  ("#9b9a95", "o", False, "Plain GNN (9)"),
}


def load():
    d = json.load(open(SRC))
    rows = []
    for cl in d["gfm_cells"].values():
        for c in cl:
            if c["collapse"] is not None:
                rows.append((c["model"], c["label"], c["frac_pred"], c["collapse"]))
    for c in d["plain_gnn_cells"]:
        rows.append((c["model"], c["label"], c["frac_pred"], c["collapse"]))
    return rows, d["meta"]["statistics"]


def main():
    rows, stats = load()
    fig, ax = plt.subplots(figsize=(7.6, 6.2), dpi=140)

    # y = x reference
    ax.plot([0, 1], [0, 1], ls="--", lw=1.6, color="#b8b7b2", zorder=1)
    ax.text(0.85, 0.895, "perfect prediction (y = x)", color="#8a8985",
            fontsize=8.5, style="italic", ha="right", rotation=45, rotation_mode="anchor")

    for model, (col, mk, filled, lab) in STYLE.items():
        xs = [r[2] for r in rows if r[0] == model]
        ys = [r[3] for r in rows if r[0] == model]
        if not xs:
            continue
        ax.scatter(xs, ys, s=(48 if model == "PlainGNN" else 74),
                   marker=mk, label=lab, zorder=3,
                   c=(col if filled else "none"),
                   edgecolors=col, linewidths=1.6,
                   alpha=(0.85 if model == "PlainGNN" else 1.0))

    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel(r"Predicted collapse   frac_pred = margin / (L $\cdot\,\|S\|$)", fontsize=11)
    ax.set_ylabel("Observed collapse threshold (rep-space budget frac)", fontsize=11)
    ax.set_title("GFM cells for the decoder-Lipschitz collapse law", fontsize=13, fontweight="bold", pad=10)
    ax.grid(True, color="#ececeb", lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=9.5,
              edgecolor="#e3e2de")

    # stats annotation box
    p = stats["pooled"]; g = stats["gfm_only"]; pl = stats["plain_only"]
    txt = (f"{stats['gfm_cells']} GFM cells + {stats['plain_gnn_cells']} plain-GNN "
           f"= {stats['total_cells']} cells\n"
           f"Pooled Spearman:  {p['spearman']:.2f}  (p={p['p']:.3f}, N={p['N']})\n"
           f"GFM cells:  {g['spearman']:.2f}  (p={g['p']:.3f}, N={g['N']})\n"
           f"Plain-GNN:  {pl['spearman']:.2f}  (p={pl['p']:.3f}, N={pl['N']})\n"
           f"per carrier:  GFT +1.00 · OpenGraph +1.00 · OFA +1.00 · GraphAny −0.80")
    ax.text(0.03, 0.97, txt, transform=ax.transAxes, va="top", ha="left", fontsize=8.6,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.5", fc="#f7f7f5", ec="#e3e2de", lw=1))

    fig.tight_layout()
    fig.savefig(OUT, bbox_inches="tight")
    print(f"[done] wrote {OUT}")


if __name__ == "__main__":
    main()

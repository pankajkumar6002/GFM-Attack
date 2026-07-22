"""Results store and LaTeX table generation (feeds paper/tables/*.tex).

A tiny JSON-backed store so every real-model run records into one place and the paper
tables regenerate deterministically. Runners and attack scripts call `record`; the paper
build calls the `latex_*` renderers via scripts/build_tables.py.
"""
from __future__ import annotations

import json
import os
from typing import Any

DEFAULT_PATH = os.environ.get("GFMATTACK_RESULTS") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "results", "results.json")


def load(path: str = DEFAULT_PATH) -> dict:
    if not os.path.exists(path):
        return {"evasion": [], "transfer": [], "causal": []}
    with open(path) as f:
        return json.load(f)


def save(store: dict, path: str = DEFAULT_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(store, f, indent=2, sort_keys=True)


def record(section: str, row: dict[str, Any], path: str = DEFAULT_PATH) -> None:
    """Append `row` to `section` (evasion|transfer|causal), replacing a same-key row."""
    store = load(path)
    store.setdefault(section, [])
    key = (row.get("model"), row.get("dataset"), row.get("attack"),
           row.get("budget"), row.get("seed"))
    store[section] = [r for r in store[section]
                      if (r.get("model"), r.get("dataset"), r.get("attack"),
                          r.get("budget"), r.get("seed")) != key]
    store[section].append(row)
    save(store, path)


def _fmt(x, nd=3):
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) else str(x)


def latex_evasion(store: dict) -> str:
    rows = sorted(store.get("evasion", []),
                  key=lambda r: (r.get("model", ""), r.get("dataset", ""), str(r.get("budget", ""))))
    lines = [r"\begin{tabular}{lllrrrr}", r"\toprule",
             r"Model & Dataset & Attack & Budget & Clean & Attacked & ASR \\", r"\midrule"]
    for r in rows:
        lines.append(
            f"{r.get('model','')} & {r.get('dataset','')} & {r.get('attack','')} & "
            f"{_fmt(r.get('budget',''),2)} & {_fmt(r.get('acc_clean',''))} & "
            f"{_fmt(r.get('acc_attacked',''))} & {_fmt(r.get('asr',''))} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def latex_causal(store: dict) -> str:
    rows = sorted(store.get("causal", []),
                  key=lambda r: (r.get("model", ""), r.get("dataset", "")))
    lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Model & Dataset & Effect & Mediated & Placebo & Clean-abl \\", r"\midrule"]
    for r in rows:
        lines.append(
            f"{r.get('model','')} & {r.get('dataset','')} & {_fmt(r.get('effect_full',''))} & "
            f"{_fmt(r.get('mediated_fraction',''))} & {_fmt(r.get('placebo_mediated_fraction',''))} & "
            f"{_fmt(r.get('acc_clean_ablated',''))} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def latex_transfer(store: dict) -> str:
    rows = sorted(store.get("transfer", []), key=lambda r: r.get("model", ""))
    lines = [r"\begin{tabular}{llrr}", r"\toprule",
             r"Model & Source domain & CDTR & Transfer ratio \\", r"\midrule"]
    for r in rows:
        lines.append(
            f"{r.get('model','')} & {r.get('source','')} & {_fmt(r.get('cdtr',''))} & "
            f"{_fmt(r.get('transfer_ratio',''))} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)

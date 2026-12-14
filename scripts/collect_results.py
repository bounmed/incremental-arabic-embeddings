# -*- coding: utf-8 -*-
"""Collate reports/*.json into the LaTeX tables used in the paper."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def rows(report_dir: Path):
    for path in sorted(report_dir.glob("*.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        parts = path.stem.split(".")
        yield {
            "composition": parts[0] if parts else "-",
            "diacritics": parts[1] if len(parts) > 1 else "-",
            "architecture": parts[2] if len(parts) > 2 else "-",
            "vocab": r.get("vocabulary_size"),
            "rho": (r.get("word_similarity") or {}).get("spearman_rho"),
            "analogy": (r.get("analogy") or {}).get("accuracy@1"),
            "map": (r.get("lexicon_retrieval") or {}).get("MAP"),
            "f1": (r.get("classification") or {}).get("macro_f1"),
        }


def latex(report_dir: Path) -> str:
    head = (
        "\\begin{tabular}{llrrrrr}\n\\hline\n"
        "Corpus & Diacritics & Arch. & $|V|$ & $\\rho$ & Analogy & Macro-F1 \\\\\n\\hline\n"
    )
    body = "".join(
        f"{r['composition']} & {r['diacritics']} & {r['architecture']} & "
        f"{r['vocab']} & {r['rho']} & {r['analogy']} & {r['f1']} \\\\\n"
        for r in rows(report_dir)
    )
    return head + body + "\\hline\n\\end{tabular}\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--out", type=Path, default=Path("reports/table.tex"))
    a = p.parse_args()
    a.out.write_text(latex(a.reports), encoding="utf-8")
    print(a.out)

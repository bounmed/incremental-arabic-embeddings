#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Turn reports/eval/*.json into the paper's tables, on a common item set.

Every metric is reported twice: on the items the model itself covers (with its
coverage), and on the items covered by ALL grid models of the same
diacritisation arm -- the only fair comparison, since a score over an easier
subset is not a better score.  Marginal means follow the factorial design.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ARCH = {"cbow": "CBOW", "sg": "SG", "fasttext_cbow": "Subword"}
ORDER = [(c, a, m) for c in ("news", "lexicon", "mixed")
         for a in ("shakl", "noshakl") for m in ("cbow", "sg", "fasttext_cbow")]


def rho(gold, pred):
    from scipy.stats import spearmanr
    return float(spearmanr(gold, pred)[0]) if len(gold) >= 10 else None


def fmt(x, digits=3):
    return "--" if x is None else f"{x:.{digits}f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reports", type=Path, default=Path("reports/eval"))
    ap.add_argument("--eval", type=Path, default=Path("eval"))
    ap.add_argument("--out", type=Path, default=Path("reports/finish"))
    args = ap.parse_args()

    grid, extra = {}, {}
    for path in sorted(args.reports.glob("*.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        if "comp" in r:
            grid[(r["comp"], r["arm"], r["arch"])] = r
        else:
            extra[path.stem] = r
    if not grid:
        raise SystemExit(f"no grid reports in {args.reports}")
    keys = [k for k in ORDER if k in grid] + sorted(k for k in grid if k not in ORDER)
    summary = {"models": len(grid), "benchmarks": {}, "rows": {}, "marginals": {}}
    cols = []                                    # (label, getter)

    # ---- word similarity -------------------------------------------------- #
    for name in sorted(next(iter(grid.values()))["similarity"]):
        gold = [float(l.split("\t")[2]) for l in
                (args.eval / f"{name}.tsv").read_text(encoding="utf-8").splitlines()
                if len(l.split("\t")) >= 3]
        common = {}
        for arm in ("shakl", "noshakl", "all"):
            members = [k for k in keys if arm == "all" or k[1] == arm]
            idx = [i for i in range(len(gold))
                   if all(grid[k]["similarity"][name]["items"][i] is not None for k in members)]
            common[arm] = idx
        summary["benchmarks"][name] = {
            "pairs": len(gold), **{f"common_{a}": len(i) for a, i in common.items()}}
        for k in keys:
            s = grid[k]["similarity"][name]
            row = summary["rows"].setdefault(".".join(k), {})
            row[f"{name}.rho_own"] = s["spearman_rho"]
            row[f"{name}.coverage"] = s["coverage"]
            row[f"{name}.rho_with_oov"] = s.get("spearman_rho_with_oov")
            for arm in (k[1], "all"):
                idx = common[arm]
                row[f"{name}.rho_common_{'arm' if arm != 'all' else 'all'}"] = rho(
                    [gold[i] for i in idx], [s["items"][i] for i in idx])
        cols.append(f"{name}.rho_common_arm")

    # ---- analogy ---------------------------------------------------------- #
    for name in sorted(next(iter(grid.values()))["analogy"]):
        length = len(grid[keys[0]]["analogy"][name]["items"])
        common = {}
        for arm in ("shakl", "noshakl", "all"):
            members = [k for k in keys if arm == "all" or k[1] == arm]
            common[arm] = [i for i in range(length)
                           if all(grid[k]["analogy"][name]["items"][i] != "-" for k in members)]
        summary["benchmarks"][name] = {
            "questions": length, **{f"common_{a}": len(i) for a, i in common.items()}}
        for k in keys:
            a = grid[k]["analogy"][name]
            row = summary["rows"].setdefault(".".join(k), {})
            row[f"{name}.acc_own"] = a["accuracy"]
            row[f"{name}.acc_top5_own"] = a.get("accuracy_top5")
            row[f"{name}.coverage"] = a["coverage"]
            for arm in (k[1], "all"):
                idx = common[arm]
                row[f"{name}.acc_common_{'arm' if arm != 'all' else 'all'}"] = (
                    sum(a["items"][i] == "1" for i in idx) / len(idx) if idx else None)
        cols.append(f"{name}.acc_common_arm")

    # ---- synonym discrimination -------------------------------------------- #
    for name in sorted(next(iter(grid.values())).get("synonyms", {})):
        length = len(grid[keys[0]]["synonyms"][name]["items"])
        common = {}
        for arm in ("shakl", "noshakl", "all"):
            members = [k for k in keys if arm == "all" or k[1] == arm]
            common[arm] = [i for i in range(length)
                           if all(grid[k]["synonyms"][name]["items"][i] is not None
                                  for k in members)]
        summary["benchmarks"][name] = {
            "pairs": length, **{f"common_{a}": len(i) for a, i in common.items()}}
        for k in keys:
            y = grid[k]["synonyms"][name]
            row = summary["rows"].setdefault(".".join(k), {})
            row[f"{name}.auc_own"] = y["auc"]
            row[f"{name}.mean_cosine"] = y["mean_cosine"]
            row[f"{name}.coverage"] = y["coverage"]
            for arm in (k[1], "all"):
                idx = common[arm]
                row[f"{name}.auc_common_{'arm' if arm != 'all' else 'all'}"] = (
                    float(np.mean([y["items"][i] for i in idx])) if idx else None)
        cols.append(f"{name}.auc_common_arm")

    # ---- classification, variants ----------------------------------------- #
    for name in sorted(next(iter(grid.values()))["classification"]):
        for k in keys:
            c = grid[k]["classification"][name]
            row = summary["rows"].setdefault(".".join(k), {})
            row[f"{name}.f1"] = c.get("macro_f1_mean")
            row[f"{name}.f1_std"] = c.get("macro_f1_std")
            row[f"{name}.token_coverage"] = c.get("token_coverage")
        cols.append(f"{name}.f1")
    if all("variants" in grid[k] for k in keys):
        for k in keys:
            v = grid[k]["variants"]
            row = summary["rows"].setdefault(".".join(k), {})
            for band in ("all", "high", "mid", "low"):
                row[f"variant.{band}"] = v[band]["clitic"]
                row[f"variant_orth.{band}"] = v[band]["orthographic"]
            row["variant.sem"] = v["all"].get("clitic_sem")
            row["variant.evaluated"] = v["all"]["evaluated"]
        cols += ["variant.all", "variant_orth.all"]

    for k in keys:
        summary["rows"][".".join(k)]["vocabulary"] = grid[k]["vocabulary_size"]

    # ---- marginal means --------------------------------------------------- #
    every = sorted({c for row in summary["rows"].values() for c in row})
    for axis, pos in (("composition", 0), ("diacritics", 1), ("architecture", 2)):
        groups = defaultdict(list)
        for k in keys:
            groups[k[pos]].append(summary["rows"][".".join(k)])
        summary["marginals"][axis] = {
            level: {c: (float(np.mean([r[c] for r in rows if r.get(c) is not None]))
                        if any(r.get(c) is not None for r in rows) else None)
                    for c in every}
            for level, rows in groups.items()}

    summary["extra"] = {
        name: {
            "vocabulary": r["vocabulary_size"],
            **{f"{n}.rho_own": s["spearman_rho"] for n, s in r["similarity"].items()},
            **{f"{n}.coverage": s["coverage"] for n, s in r["similarity"].items()},
            **{f"{n}.acc_own": a["accuracy"] for n, a in r["analogy"].items()},
            **{f"{n}.coverage": a["coverage"] for n, a in r["analogy"].items()},
            **{f"{n}.auc_own": y["auc"] for n, y in r.get("synonyms", {}).items()},
            **{f"{n}.f1": c.get("macro_f1_mean") for n, c in r["classification"].items()},
            **({"variant.all": r["variants"]["all"]["clitic"]} if "variants" in r else {}),
        } for name, r in extra.items()}

    for name in ("seed_variance", "vocab_recovery", "chain"):
        path = args.out / f"{name}.json"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            if name == "seed_variance":
                data.pop("pairs", None)
            summary[name] = data

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- LaTeX + console --------------------------------------------------- #
    lines = ["% generated by scripts/collect_finish.py -- do not edit",
             "% columns: " + " | ".join(cols)]
    for k in keys:
        row = summary["rows"][".".join(k)]
        cells = [fmt(row.get(c)) for c in cols]
        lines.append(f"{k[0]} & {k[1]} & {ARCH.get(k[2], k[2])} & "
                     f"{row['vocabulary']:,} & " + " & ".join(cells) + r" \\")
    (args.out / "table_eval.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("benchmarks:", json.dumps(summary["benchmarks"], ensure_ascii=False))
    print("\n" + " | ".join(["model".ljust(28)] + [c[-22:].rjust(22) for c in cols]))
    for k in keys:
        row = summary["rows"][".".join(k)]
        print(" | ".join([".".join(k).ljust(28)] + [fmt(row.get(c)).rjust(22) for c in cols]))
    for axis, levels in summary["marginals"].items():
        print(f"\nmarginal means by {axis}:")
        for level, vals in levels.items():
            print("  " + level.ljust(16) + "  ".join(f"{c[-18:]}={fmt(vals.get(c))}" for c in cols))
    print(f"\nwrote {args.out / 'summary.json'} and {args.out / 'table_eval.tex'}")


if __name__ == "__main__":
    main()

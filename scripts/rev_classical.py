#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate saved models on a held-out classification task (R2.4, R2.5).

The classical task (``eval/classification_openiti``) was built after the
revision chains and the grid had run, so no report contains it.  The models
those jobs saved are enough: the 24 grid models, the base models, the kept
final models of the chains (seeds 42 and 1, stream order A) and the two
retrained references.  Nothing is trained here.

Writes one JSON with a score per model (own vocabulary; for the grid also the
vocabulary every grid model shares) and paired bootstrap intervals over the
documents for the contrasts the paper discusses.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arabemb.evaluate import load_kv                                  # noqa: E402
from arabemb.extrinsic import classify, load_documents, paired_bootstrap  # noqa: E402

COMPOSITIONS = ("news", "mixed", "lexicon", "balanced")
ARMS = ("noshakl", "shakl")
ARCHITECTURES = ("cbow", "sg", "fasttext_cbow")
RULES = ("increment", "cumulative", "replay", "replay_random")


def base_path(models: Path, seed: int) -> Path:
    if seed == 42:
        return models / "lexicon.noshakl.cbow.model.kv"
    return models / "seeds" / f"lexicon.noshakl.cbow.seed{seed}.model.kv"


def retrained_path(models: Path, seed: int) -> Path:
    if seed == 42:
        return models / "retrained_from_scratch.model.kv"
    return models / "seeds" / f"retrained_from_scratch.seed{seed}.model.kv"


def slim(result: dict) -> dict:
    keep = ("documents", "classes", "empty_documents", "token_coverage",
            "macro_f1_mean", "macro_f1_std", "macro_f1_pooled", "predicted")
    return {k: result[k] for k in keep if k in result}


def contrast(gold: str, a: dict, b: dict) -> dict:
    """Interval for score(b) - score(a)."""
    return paired_bootstrap(gold, a["predicted"], b["predicted"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--task", type=Path, default=Path("eval/classification_openiti"))
    ap.add_argument("--grid", type=Path, default=Path("models_rev/grid"))
    ap.add_argument("--models", type=Path, default=Path("models"))
    ap.add_argument("--final", type=Path, default=Path("models_rev/final"))
    ap.add_argument("--seeds", type=int, nargs="*", default=[42, 1, 2, 3, 4])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    docs, labels, digest = load_documents(args.task)
    report = {"schema": "arabemb/classical/1", "task": str(args.task),
              "sample_sha256": digest, "documents": len(docs),
              "grid": {}, "incremental": {}, "contrasts": {}}
    gold = None

    # ---- grid: own vocabulary, then the vocabulary all grid models share
    grid_paths = {}
    for c, a, m in itertools.product(COMPOSITIONS, ARMS, ARCHITECTURES):
        path = args.grid / f"{c}.{a}.{m}.model.kv"
        if path.exists():
            grid_paths[f"{c}.{a}.{m}"] = path
    shared = None
    for name, path in grid_paths.items():
        vocabulary = set(load_kv(path).key_to_index)
        shared = vocabulary if shared is None else shared & vocabulary
    report["grid_shared_vocabulary"] = len(shared or ())
    for name, path in grid_paths.items():
        kv = load_kv(path)
        own = classify(kv, docs, labels)
        gold = gold or own["gold"]
        report["grid"][name] = {"model": str(path), "vocabulary": len(kv.key_to_index),
                                "own": slim(own),
                                "shared": slim(classify(kv, docs, labels, allowed=shared))}
        print(f"grid {name}: {own['macro_f1_pooled']:.4f} "
              f"(coverage {own['token_coverage']:.3f})", flush=True)

    # ---- incremental study: base, kept chain ends, retrained
    inc = report["incremental"]
    for seed in args.seeds:
        for tag, path in ([(f"base.s{seed}", base_path(args.models, seed)),
                           (f"retrained.s{seed}", retrained_path(args.models, seed))]
                          + [(f"{rule}.s{seed}", args.final / f"chain.cbow.s{seed}.oA.{rule}.kv")
                             for rule in RULES]):
            if not path.exists():
                continue
            kv = load_kv(path)
            result = classify(kv, docs, labels)
            gold = gold or result["gold"]
            inc[tag] = {"model": str(path), "vocabulary": len(kv.key_to_index),
                        "own": slim(result)}
            print(f"incremental {tag}: {result['macro_f1_pooled']:.4f} "
                  f"(coverage {result['token_coverage']:.3f})", flush=True)
    report["gold"] = gold

    # ---- contrasts
    out = report["contrasts"]
    for a, m in itertools.product(ARMS, ARCHITECTURES):
        for c1, c2 in itertools.combinations(COMPOSITIONS, 2):
            k1, k2 = f"{c1}.{a}.{m}", f"{c2}.{a}.{m}"
            if k1 in report["grid"] and k2 in report["grid"]:
                for view in ("own", "shared"):
                    out[f"grid {view} {a}.{m}: {c2} minus {c1}"] = contrast(
                        gold, report["grid"][k1][view], report["grid"][k2][view])
    for c, m in itertools.product(COMPOSITIONS, ARCHITECTURES):
        k1, k2 = f"{c}.noshakl.{m}", f"{c}.shakl.{m}"
        if k1 in report["grid"] and k2 in report["grid"]:
            out[f"grid own {c}.{m}: shakl minus noshakl"] = contrast(
                gold, report["grid"][k1]["own"], report["grid"][k2]["own"])
    pairs = [("base", "increment"), ("increment", "cumulative"), ("cumulative", "replay"),
             ("replay_random", "replay"), ("increment", "retrained"), ("replay", "retrained"),
             ("base", "retrained")]
    for seed in args.seeds:
        for x, y in pairs:
            k1, k2 = f"{x}.s{seed}", f"{y}.s{seed}"
            if k1 in inc and k2 in inc:
                out[f"incremental s{seed}: {y} minus {x}"] = contrast(
                    gold, inc[k1]["own"], inc[k2]["own"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

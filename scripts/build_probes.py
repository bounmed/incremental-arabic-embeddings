#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Frequency-stratified probe words for the clitic-variant measurement.

The first version of the paper measured variant rates on five hand-picked
words.  This draws a few hundred probes instead, with no hand selection:

  * candidates are the words present in EVERY model given (so every model is
    probed with exactly the same words, including the diacritised arm);
  * only plain Arabic-letter words of 4+ characters, minus the most frequent
    ``--skip-top`` (function words);
  * candidates are ordered by mean frequency rank across the models and cut
    into high / mid / low bands, from which equal samples are drawn (seeded).
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ARABIC_WORD = re.compile(r"^[ء-ي]{4,}$")
BANDS = (("high", 0.00, 0.10), ("mid", 0.10, 0.40), ("low", 0.40, 1.00))


def vocabulary(path: Path) -> list[str]:
    """Read ``index_to_key`` without mapping the (possibly 2.4 GB) arrays."""
    from gensim.models import KeyedVectors
    return list(KeyedVectors.load(str(path), mmap="r").index_to_key)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=Path("eval/probes.json"))
    ap.add_argument("--per-band", type=int, default=100)
    ap.add_argument("--skip-top", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ranks: dict[str, list[int]] = {}
    for n, path in enumerate(args.models):
        vocab = vocabulary(path)
        position = {w: i for i, w in enumerate(vocab)}
        if n == 0:
            ranks = {w: [i] for w, i in position.items() if ARABIC_WORD.match(w)}
        else:
            ranks = {w: r + [position[w]] for w, r in ranks.items() if w in position}
        print(f"{path.name}: |V|={len(vocab):,}  shared candidates={len(ranks):,}", flush=True)

    ordered = sorted(ranks, key=lambda w: (float(np.mean(ranks[w])), w))
    ordered = [w for w in ordered if min(ranks[w]) >= args.skip_top]
    rng = np.random.default_rng(args.seed)
    bands, meta = {}, {}
    for name, lo, hi in BANDS:
        segment = ordered[int(lo * len(ordered)): int(hi * len(ordered))]
        take = min(args.per_band, len(segment))
        chosen = sorted(rng.choice(len(segment), size=take, replace=False))
        bands[name] = [segment[i] for i in chosen]
        meta[name] = {"candidates": len(segment), "sampled": take,
                      "mean_rank_range": [float(np.mean(ranks[segment[0]])),
                                          float(np.mean(ranks[segment[-1]]))] if segment else None}
    payload = {"schema": "arabemb/probes/1", "seed": args.seed,
               "models": [str(p) for p in args.models],
               "shared_candidates": len(ordered), "skip_top": args.skip_top,
               "band_definition": {n: [lo, hi] for n, lo, hi in BANDS},
               "bands_meta": meta, "bands": bands}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out}: " + ", ".join(f"{k}={len(v)}" for k, v in bands.items()))


if __name__ == "__main__":
    main()

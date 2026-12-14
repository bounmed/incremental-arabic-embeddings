#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""How close does an incremental chain get to a model retrained on everything?

For each chain end-state: vocabulary recall against the retrained reference,
and whether the words it has got the neighbours the reference gives them --
separately for words the per-increment chain already had ("retained") and for
words only cumulative thresholding admits ("recovered").  The neighbour pool is
fixed (the reference's most frequent words that every model has) so the
numbers are comparable across chains.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arabemb.drift import drift_report, neighbour_agreement   # noqa: E402
from arabemb.evaluate import load_kv            # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--baseline", type=Path, required=True,
                    help="end of the per-increment-threshold chain")
    ap.add_argument("--candidate", action="append", default=[], metavar="NAME=PATH")
    ap.add_argument("--base", type=Path, default=None,
                    help="the model before any update (v1)")
    ap.add_argument("--reference-other-seed", type=Path, default=None,
                    help="the reference retrained under another seed: the "
                         "ceiling any chain could reach")
    ap.add_argument("--pool", type=int, default=50_000)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    ref = load_kv(args.reference)
    base = load_kv(args.baseline)
    models = {"per_increment": base}
    for item in args.candidate:
        name, _, path = item.partition("=")
        models[name] = load_kv(Path(path))

    ref_vocab = set(ref.key_to_index)
    base_vocab = set(base.key_to_index)
    everywhere = set.intersection(*(set(m.key_to_index) for m in models.values()))
    if args.reference_other_seed:
        models["reference_other_seed"] = load_kv(args.reference_other_seed)
    pool = [w for w in ref.index_to_key if w in everywhere][: args.pool]
    retained = [w for w in ref.index_to_key if w in base_vocab]
    report = {"reference": str(args.reference), "reference_vocabulary": len(ref_vocab),
              "pool": len(pool), "models": {}}
    for name, kv in models.items():
        vocab = set(kv.key_to_index)
        recovered = [w for w in ref.index_to_key if w in vocab and w not in base_vocab]
        top = drift_report(ref, kv)
        row = {
            "top5000_jaccard@10": top["neighbourhood_jaccard@10_mean"],
            "top5000_aligned_cosine": top["aligned_cosine_mean"],
            "vocabulary": len(vocab),
            "in_reference": len(vocab & ref_vocab),
            "recall": round(len(vocab & ref_vocab) / len(ref_vocab), 4),
            "missing": len(ref_vocab - vocab),
            "not_in_reference": len(vocab - ref_vocab),
            "retained_words": neighbour_agreement(ref, kv, retained, pool_words=pool),
        }
        if recovered:
            row["recovered_count"] = len(recovered)
            row["recovered_words"] = neighbour_agreement(ref, kv, recovered, pool_words=pool)
        report["models"][name] = row
        print(name, json.dumps(row, ensure_ascii=False), flush=True)
    if args.base:
        v1 = load_kv(args.base)
        top = drift_report(ref, v1)
        report["models"]["no_update"] = {
            "vocabulary": len(v1),
            "recall": round(len(set(v1.key_to_index) & ref_vocab) / len(ref_vocab), 4),
            "top5000_jaccard@10": top["neighbourhood_jaccard@10_mean"],
            "top5000_aligned_cosine": top["aligned_cosine_mean"]}
        print("no_update", json.dumps(report["models"]["no_update"]), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Score the RiverText checkpoints with the measures used for the gensim chains (R2.1).

Input: the checkpoints written by ``rev_rivertext_trial.py`` (vectors of the
most frequent types after the base corpus and after each increment).
Measures, all with the functions the chain reports use:
  - stability of each version against the previous one and against version 1,
    on the fixed anchor list of the study;
  - agreement of every version with the retrained gensim reference (frequent
    types, types the per-increment rule keeps, types it loses);
  - vocabulary recall of the reference vocabulary;
  - the two classification tasks.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arabemb.drift import drift_report                                # noqa: E402
from arabemb.evaluate import load_kv                                  # noqa: E402
from arabemb.extrinsic import classify, load_documents                # noqa: E402
from arabemb.fidelity import fidelity                                 # noqa: E402


def types_at(prefix: str, min_count: int) -> set:
    rows = [line.split("\t") for line in
            Path(prefix + ".vocab.tsv").read_text(encoding="utf-8").split("\n")]
    return {w for w, c in rows if int(c) >= min_count}


def load_checkpoint(prefix: str, min_count: int, suffix: str = "", only: set | None = None):
    """``only``: keep exactly these types (used when the stream counts of a
    multi-pass run are inflated and the single-pass run defines the inventory)."""
    from gensim.models import KeyedVectors
    vectors = np.load(prefix + suffix + ".npy")
    rows = [line.split("\t") for line in
            Path(prefix + ".vocab.tsv").read_text(encoding="utf-8").split("\n")]
    if only is not None:
        keep = [i for i, (w, _) in enumerate(rows) if w in only]
    else:
        keep = [i for i, (_, c) in enumerate(rows) if int(c) >= min_count]
    kv = KeyedVectors(vectors.shape[1])
    kv.add_vectors([rows[i][0] for i in keep], vectors[keep])
    for i in keep:
        kv.set_vecattr(rows[i][0], "count", int(rows[i][1]))
    return kv, len(rows)


def restrict(kv, words):
    from gensim.models import KeyedVectors
    words = [w for w in words if w in kv.key_to_index]
    small = KeyedVectors(kv.vector_size)
    small.add_vectors(words, np.asarray([kv[w] for w in words]))
    return small


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--prefix", required=True, help="checkpoint prefix, without .vN")
    ap.add_argument("--versions", type=int, default=4)
    ap.add_argument("--min-count", type=int, default=10,
                    help="types below this stream count are left out, as in the gensim models")
    ap.add_argument("--anchors", type=Path, default=Path("reports/revision/audit/anchors.txt"))
    ap.add_argument("--reference", type=Path, default=Path("models/retrained_from_scratch.model.kv"))
    ap.add_argument("--increment-chain", type=Path,
                    default=Path("models_rev/final/chain.cbow.s42.oA.increment.kv"),
                    help="its vocabulary defines the kept / recovered split")
    ap.add_argument("--classification", type=Path, nargs="*",
                    default=[Path("eval/classification_labr"), Path("eval/classification_openiti")])
    ap.add_argument("--suffix", default="", help='".in" scores the input vectors alone')
    ap.add_argument("--types-from", default=None,
                    help="prefix of a single-pass run: version n keeps the types that run has "
                         "at --min-count in its version n")
    ap.add_argument("--floor-with", default=None,
                    help="prefix of the same configuration under another seed: agreement of "
                         "the two runs on the anchors, for every version both have")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    anchors = args.anchors.read_text(encoding="utf-8").split()
    ref = load_kv(args.reference)
    per_increment = set(load_kv(args.increment_chain).key_to_index)
    tasks = {f.name: load_documents(f) for f in args.classification if f.is_dir()}

    report = {"schema": "arabemb/rivertext-eval/1", "prefix": args.prefix,
              "min_count": args.min_count, "anchors": len(anchors), "suffix": args.suffix,
              "types_from": args.types_from, "floor_with": args.floor_with,
              "reference": str(args.reference), "versions": []}
    previous = first = None
    for n in range(1, args.versions + 1):
        only = types_at(f"{args.types_from}.v{n}", args.min_count) if args.types_from else None
        kv, saved = load_checkpoint(f"{args.prefix}.v{n}", args.min_count, args.suffix, only)
        small = restrict(kv, anchors)
        row = {"version": n, "types_saved": saved, "vocabulary_at_min_count": len(kv),
               "anchors_present": len(small)}
        if only is not None:
            row["types_expected"] = len(only)
        if args.floor_with and Path(f"{args.floor_with}.v{n}{args.suffix}.npy").exists():
            other, _ = load_checkpoint(f"{args.floor_with}.v{n}", args.min_count, args.suffix, only)
            d = drift_report(small, restrict(other, anchors))
            row["seed_floor"] = {"other": f"{args.floor_with}.v{n}", "anchors": d["shared_vocabulary"],
                                 "jaccard@10": round(d["neighbourhood_jaccard@10_mean"], 4),
                                 "aligned_cosine": round(d["aligned_cosine_mean"], 4)}
            del other
        if previous is not None:
            a = drift_report(previous, small)
            b = drift_report(first, small)
            row["stability_vs_previous"] = {
                "anchors": a["shared_vocabulary"],
                "jaccard@10": round(a["neighbourhood_jaccard@10_mean"], 4),
                "aligned_cosine": round(a["aligned_cosine_mean"], 4)}
            row["stability_vs_first"] = {
                "anchors": b["shared_vocabulary"],
                "jaccard@10": round(b["neighbourhood_jaccard@10_mean"], 4),
                "aligned_cosine": round(b["aligned_cosine_mean"], 4)}
        f = fidelity(ref, kv, per_increment)
        row["against_reference"] = {
            "recall": f["recall"], "top5000_jaccard@10": f["top5000_jaccard@10"],
            "kept_words": f["kept_words"], "recovered_words": f.get("recovered_words"),
            "recovered_count": f.get("recovered_count")}
        row["classification"] = {}
        for name, (docs, labels, digest) in tasks.items():
            c = classify(kv, docs, labels)
            row["classification"][name] = {k: c[k] for k in (
                "macro_f1_mean", "macro_f1_std", "macro_f1_pooled", "token_coverage",
                "predicted")}
        report["versions"].append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "classification"},
                         ensure_ascii=False)[:600], flush=True)
        print({k: (v["macro_f1_mean"], v["token_coverage"])
               for k, v in row["classification"].items()}, flush=True)
        previous = small
        first = first or small

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

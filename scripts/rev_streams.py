#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the increment streams of the revision and say what each rule admits.

From the news corpus (one sentence per line, in document order) this writes

  stream_interleaved_{1,2,3}.txt   line n goes to slice n mod 3 -- the three
                                   slices have the same composition (the
                                   stream of the submitted paper)
  stream_blocks_{1,2,3}.txt        three consecutive thirds in document order
                                   -- each increment is a different part of
                                   the collection, so the composition shifts
                                   from one update to the next

and, from the base corpus, three disjoint thirds used as "no new text"
controls.  ``streams.json`` records sizes and digests, how different the
increments of each stream are from one another, the named stream orders, and
-- for every order -- the words each thresholding rule admits at each update.
That table needs no training: admission depends on counts only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arabemb import pending as pending_state            # noqa: E402
from arabemb.fidelity import simulate_rules             # noqa: E402

ORDERS = {
    "A": ("interleaved", (1, 2, 3)),     # the submitted paper
    "B": ("interleaved", (3, 1, 2)),
    "C": ("blocks", (1, 2, 3)),          # document order
    "D": ("blocks", (3, 2, 1)),          # document order reversed
}


def split(source: Path, out: Path, stem: str, parts: int, mode: str) -> list[Path]:
    paths = [out / f"{stem}_{k}.txt" for k in range(1, parts + 1)]
    if all(p.exists() for p in paths):
        return paths
    total = 0
    if mode == "blocks":
        with open(source, "rb") as handle:
            for _ in handle:
                total += 1
    sinks = [open(p, "wb") for p in paths]
    try:
        with open(source, "rb") as handle:
            for number, line in enumerate(handle, start=1):
                if mode == "interleaved":            # awk: NR % parts == k % parts
                    slot = (number % parts or parts) - 1
                else:
                    slot = min(parts - 1, (number - 1) * parts // total)
                sinks[slot].write(line)
    finally:
        for sink in sinks:
            sink.close()
    return paths


def describe(path: Path) -> tuple[dict, Counter]:
    counts, sentences, tokens = pending_state.count_tokens(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"path": str(path), "sentences": sentences, "tokens": tokens,
            "types": len(counts), "sha256": digest}, counts


def contrast(a: Counter, b: Counter, min_count: int) -> dict:
    """How different two increments are: frequent-type overlap and JS divergence."""
    import math
    fa = {w for w, n in a.items() if n >= min_count}
    fb = {w for w, n in b.items() if n >= min_count}
    ta, tb = sum(a.values()), sum(b.values())
    js = 0.0
    for w in set(a) | set(b):
        p, q = a.get(w, 0) / ta, b.get(w, 0) / tb
        m = (p + q) / 2
        if p:
            js += 0.5 * p * math.log2(p / m)
        if q:
            js += 0.5 * q * math.log2(q / m)
    return {"frequent_type_jaccard": round(len(fa & fb) / max(1, len(fa | fb)), 4),
            "jensen_shannon_bits": round(js, 4)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--news", type=Path, default=Path("build/news.noshakl.txt"))
    ap.add_argument("--base-corpus", type=Path, default=Path("build/lexicon.noshakl.txt"))
    ap.add_argument("--base-kv", type=Path, default=Path("models/lexicon.noshakl.cbow.model.kv"))
    ap.add_argument("--existing", type=Path, default=Path("build"),
                    help="folder holding increment_{1,2,3}.txt of the submitted study")
    ap.add_argument("--out", type=Path, default=Path("build_rev"))
    ap.add_argument("--min-count", type=int, default=10)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    files, counts = {}, {}
    for mode in ("interleaved", "blocks"):
        for k, path in enumerate(split(args.news, args.out, f"stream_{mode}", 3, mode), 1):
            files[f"{mode}_{k}"], counts[f"{mode}_{k}"] = describe(path)
    controls = {}
    for k, path in enumerate(split(args.base_corpus, args.out, "control_base", 3,
                                   "interleaved"), 1):
        controls[f"control_base_{k}"], _ = describe(path)

    same = {}
    for k in (1, 2, 3):
        old = args.existing / f"increment_{k}.txt"
        if old.exists():
            same[f"increment_{k}"] = (hashlib.sha256(old.read_bytes()).hexdigest()
                                      == files[f"interleaved_{k}"]["sha256"])

    from gensim.models import KeyedVectors
    vocab = KeyedVectors.load(str(args.base_kv), mmap="r").key_to_index
    base_pending = pending_state.bootstrap(vocab, [args.base_corpus])
    orders = {}
    for name, (mode, sequence) in ORDERS.items():
        keys = [f"{mode}_{k}" for k in sequence]
        sim = simulate_rules(vocab, base_pending, [counts[k] for k in keys], args.min_count)
        orders[name] = {"stream": mode, "sequence": list(sequence),
                        "increments": [files[k]["path"] for k in keys],
                        "admission": sim["versions"]}
    report = {
        "schema": "arabemb/streams/1", "news": str(args.news),
        "base_corpus": str(args.base_corpus), "min_count": args.min_count,
        "base_vocabulary": len(vocab), "base_pending_types": len(base_pending),
        "increments": files, "controls": controls,
        "interleaved_equals_submitted_increments": same,
        "difference_between_increments": {
            mode: {f"{i}_vs_{j}": contrast(counts[f"{mode}_{i}"], counts[f"{mode}_{j}"],
                                           args.min_count)
                   for i, j in ((1, 2), (1, 3), (2, 3))}
            for mode in ("interleaved", "blocks")},
        "orders": orders,
    }
    target = args.out / "streams.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, order in orders.items():
        gaps = [v["gap_cumulative_minus_per_increment"] for v in order["admission"]]
        sizes = [v["cumulative"]["vocabulary"] for v in order["admission"]]
        print(f"order {name} ({order['stream']} {order['sequence']}): "
              f"cumulative |V| {sizes}, gap {gaps}")
    print("wrote", target)


if __name__ == "__main__":
    main()

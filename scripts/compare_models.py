#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pairwise stability between models: the noise floor for drift numbers.

Give it the same configuration trained under several seeds and it reports how
much two *independent* trainings on identical data disagree, with exactly the
protocol the incremental study uses (5,000 most frequent shared words,
Procrustes-aligned cosine, Jaccard@10) plus a whole-vocabulary variant.
An update that scores above this floor changes the space less than a retrain.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arabemb.drift import drift_report, neighbour_agreement   # noqa: E402
from arabemb.evaluate import load_kv                          # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args()

    kvs = {str(p): load_kv(p) for p in args.models}
    pairs = []
    for a, b in itertools.combinations(kvs, 2):
        top = drift_report(kvs[a], kvs[b], k=args.k)
        top.pop("stability_interpretation", None)
        full = neighbour_agreement(kvs[a], kvs[b], k=args.k)
        pairs.append({"a": a, "b": b, "top5000": top, "whole_vocabulary": full})
        print(f"{Path(a).name} vs {Path(b).name}: "
              f"J@{args.k}={top[f'neighbourhood_jaccard@{args.k}_mean']:.4f} "
              f"cos={top['aligned_cosine_mean']:.4f} "
              f"J_full={full[f'jaccard@{args.k}_mean']:.4f}", flush=True)

    def stats(values):
        v = np.asarray(values, dtype=float)
        return {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()),
                "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "n": len(v)}

    key = f"neighbourhood_jaccard@{args.k}_mean"
    summary = {
        "models": list(kvs),
        "pairs": pairs,
        "jaccard_top5000": stats([p["top5000"][key] for p in pairs]),
        "jaccard_top5000_p05": stats(
            [p["top5000"][f"neighbourhood_jaccard@{args.k}_p05"] for p in pairs]),
        "aligned_cosine_top5000": stats(
            [p["top5000"]["aligned_cosine_mean"] for p in pairs]),
        "jaccard_whole_vocabulary": stats(
            [p["whole_vocabulary"][f"jaccard@{args.k}_mean"] for p in pairs]),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("pairs", "models")},
                     indent=2))


if __name__ == "__main__":
    main()

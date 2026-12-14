# -*- coding: utf-8 -*-
"""Profile built corpora: sentences, tokens, types, hapax share, TTR.

`build_corpus` records sentence and token counts as it streams, but not the
type inventory -- counting types needs the whole vocabulary in memory, which is
wasteful during a build that may be discarded. This is the separate pass that
fills the corpus-statistics table in the paper.

    python scripts/corpus_stats.py --build build --out reports/corpus_stats.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def profile(path: Path) -> dict:
    counter: Counter[str] = Counter()
    sentences = tokens = 0
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.split()
            if not parts:
                continue
            sentences += 1
            tokens += len(parts)
            counter.update(parts)
    types = len(counter)
    hapax = sum(1 for c in counter.values() if c == 1)
    return {
        "sentences": sentences,
        "tokens": tokens,
        "types": types,
        "hapax_types": hapax,
        "hapax_share": round(hapax / types, 4) if types else 0.0,
        "type_token_ratio": round(types / tokens, 6) if tokens else 0.0,
        "types_min_count_10": sum(1 for c in counter.values() if c >= 10),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=Path("build"))
    parser.add_argument("--out", type=Path, default=Path("reports/corpus_stats.json"))
    parser.add_argument("--pattern", default="*.txt")
    args = parser.parse_args()

    results = {}
    for path in sorted(args.build.glob(args.pattern)):
        if path.name.startswith("increment") or ".manifest" in path.name:
            continue
        print(f"profiling {path.name} ...", flush=True)
        results[path.name] = profile(path)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2),
                        encoding="utf-8")

    print(f"\n{'corpus':28s} {'sentences':>12s} {'tokens':>13s} {'types':>10s} "
          f"{'hapax%':>7s} {'TTR':>8s}")
    for name, s in results.items():
        print(f"{name:28s} {s['sentences']:>12,} {s['tokens']:>13,} "
              f"{s['types']:>10,} {s['hapax_share']*100:>6.1f}% {s['type_token_ratio']:>8.5f}")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()

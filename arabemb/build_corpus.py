# -*- coding: utf-8 -*-
"""Build a reproducible, normalised corpus variant plus a provenance manifest.

Usage
-----
    python -m arabemb.build_corpus --spec configs/corpus_lexicon.json \
        --preset noshakl --out build/lexicon.noshakl.txt

Differences from the original ``prepare.py``:
  * the output is opened in ``"w"``, not ``"a"``, so re-running cannot silently
    duplicate the entire corpus;
  * sentence segmentation happens before punctuation removal;
  * exact-duplicate sentences are dropped (lexica quote one another heavily);
  * a JSON manifest records the normaliser flags, per-source token/type counts,
    input SHA-256 digests and the output digest.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from .corpus import CorpusSource, StreamingCorpus, sha256_of, write_manifest
from .normalize import PRESETS, Normalizer, NormalizerConfig

log = logging.getLogger("arabemb.build_corpus")


class CorpusSpecError(RuntimeError):
    """A corpus specification that cannot produce a corpus."""


def load_spec(spec_path: Path) -> tuple[Path, list[CorpusSource]]:
    """Resolve a spec, refusing to proceed when a required source is empty.

    ``root`` is resolved relative to the spec file, not the working directory,
    so a spec can be run from anywhere. A source that matches nothing is an
    error unless it is declared ``"optional": true`` -- silently building an
    empty corpus and reporting success is worse than stopping.
    """
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    root = (spec_path.parent / spec.get("root", ".")).resolve()
    if not root.is_dir():
        raise CorpusSpecError(
            f"root {root} does not exist. `root` in {spec_path} is resolved "
            f"relative to the spec file itself."
        )

    sources = [CorpusSource.from_spec(s, root) for s in spec["sources"]]
    resolved = [s for s in sources if s.paths]
    empty = [s for s in sources if not s.paths]

    for source in empty:
        level = log.warning if source.optional else log.error
        level("source %r matched no files. Patterns tried:", source.name)
        for pattern in source.patterns:
            level("    %s", pattern)

    required_empty = [s.name for s in empty if not s.optional]
    if required_empty:
        raise CorpusSpecError(
            "required sources matched no files: "
            + ", ".join(required_empty)
            + f". Root resolved to {root}; check the paths in {spec_path}."
        )
    if not resolved:
        raise CorpusSpecError(f"no source in {spec_path} matched any file")

    declared = [s.name for s in resolved if s.weight != 1.0]
    if declared:
        log.info("spec declares budget weights for: %s", ", ".join(declared))
    for source in resolved:
        log.info("source %r: %d file(s)", source.name, len(source.paths))
    return root, resolved


def build(
    spec_path: Path,
    out_path: Path,
    preset: str = "noshakl",
    overrides: dict | None = None,
    deduplicate: bool = True,
    limit_sentences: int | None = None,
    token_budget: int | None = None,
    budget_mode: str = "proportional",
    budget_seed: int = 42,
) -> dict:
    root, sources = load_spec(spec_path)
    cfg = PRESETS[preset]
    if overrides:
        cfg = NormalizerConfig(**{**cfg.as_dict(), **overrides})
    corpus = StreamingCorpus(
        sources, Normalizer(cfg), deduplicate=deduplicate,
        limit_sentences=limit_sentences, token_budget=token_budget,
        budget_mode=budget_mode, budget_seed=budget_seed,
    )
    if token_budget:
        log.info("token budget %d, mode=%s, seed=%d", token_budget,
                 budget_mode, budget_seed)
        for name, share in corpus.allocations().items():
            log.info("  %-16s allocated %s tokens", name, f"{share:,}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    n_sent = n_tok = 0
    with open(out_path, "w", encoding="utf-8") as out:
        for tokens in corpus:
            out.write(" ".join(tokens))
            out.write("\n")
            n_sent += 1
            n_tok += len(tokens)
            if n_sent % 500_000 == 0:
                log.info("%d sentences / %d tokens", n_sent, n_tok)

    if n_sent == 0:
        raise CorpusSpecError(
            f"{out_path} is empty: every candidate sentence was filtered out. "
            "Check the encoding of the inputs and the min_arabic_ratio setting."
        )

    manifest = {
        "output": str(out_path),
        "output_sha256": sha256_of(out_path),
        "preset": preset,
        "normalizer": cfg.as_dict(),
        "deduplicate": deduplicate,
        "token_budget": token_budget,
        "budget_mode": budget_mode if token_budget else None,
        "budget_seed": budget_seed if token_budget else None,
        "sentences": n_sent,
        "tokens": n_tok,
        "_stats_note": (
            "per-source counts are the UNIQUE contribution of that source "
            "given the sources listed before it; with deduplication on, a "
            "source whose text is already present earlier reports zero"
        ),
        "elapsed_seconds": round(time.time() - started, 2),
        "sources": [
            {
                "name": s.name,
                "genre": s.genre,
                "license": s.license,
                "files": [str(p.relative_to(root)) if root in p.parents else str(p)
                          for p in s.paths],
                "stats": corpus.stats.get(s.name, {}),
            }
            for s in sources
        ],
    }
    write_manifest(out_path.with_suffix(out_path.suffix + ".manifest.json"), manifest)
    log.info("wrote %s (%d sentences, %d tokens)", out_path, n_sent, n_tok)
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--preset", choices=sorted(PRESETS), default="noshakl")
    parser.add_argument("--no-dedup", action="store_true")
    parser.add_argument("--limit-sentences", type=int, default=None,
                        help="cap for smoke tests; omit for the full build")
    parser.add_argument("--token-budget", type=int, default=None, metavar="N",
                        help="cap the corpus at N tokens, allocated across "
                             "sources and sampled at whole-file granularity. "
                             "Use the SAME N for every composition that will "
                             "be compared, otherwise a genre effect and a "
                             "corpus-size effect cannot be told apart.")
    parser.add_argument("--budget-mode",
                        choices=("proportional", "equal", "weight"),
                        default="proportional",
                        help="proportional: split by source byte size (keeps "
                             "the collection's natural imbalance); equal: the "
                             "same share to every source; weight: the shares "
                             "declared per source in the spec")
    parser.add_argument("--budget-seed", type=int, default=42,
                        help="seed for the whole-file sampling order")
    args = parser.parse_args(argv)

    logging.basicConfig(
        format="%(asctime)s %(levelname)s %(name)s: %(message)s", level=logging.INFO
    )
    try:
        build(
            args.spec, args.out, preset=args.preset,
            deduplicate=not args.no_dedup, limit_sentences=args.limit_sentences,
            token_budget=args.token_budget, budget_mode=args.budget_mode,
            budget_seed=args.budget_seed,
        )
    except CorpusSpecError as exc:
        log.error("%s", exc)
        raise SystemExit(2)


if __name__ == "__main__":
    main()

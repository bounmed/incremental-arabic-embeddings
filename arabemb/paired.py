# -*- coding: utf-8 -*-
"""Build the two diacritization arms of a corpus as a strictly paired sample.

Why this exists
---------------
``build_corpus`` builds one arm at a time.  Run twice, once per preset, it does
*not* give two views of the same sentences, for three reasons:

1. the Arabic-letter ratio that filters non-Arabic lines is computed on the
   normalised text, and diacritics are not letters: a fully vocalised sentence
   scores 0.5-0.6 and is dropped from the diacritized arm when it falls under
   the 0.5 threshold, while its bare form (ratio 1.0) stays in the other arm;
2. exact-duplicate removal acts on the normalised text, so two sentences that
   differ only in their diacritics are one sentence in the undiacritized arm
   and two in the diacritized arm;
3. the token budget is then filled independently, so after the first such
   difference the two arms draw different text from the tail of each source.

Here every decision (filter, minimum length, duplicate removal, budget) is
taken once, on the **primary** arm, and each accepted sentence is written to
both files.  Line *i* of one file is line *i* of the other.  With
``primary="noshakl"`` the primary output is byte-identical to what
``build_corpus --preset noshakl`` writes for the same spec, budget and seed, so
models already trained on that arm stay valid; only the diacritized arm
changes.

The counters in the manifest say how often each of the three effects occurred,
i.e. how far two independently built arms were from being paired.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from collections import Counter
from pathlib import Path
from typing import Iterator

from .build_corpus import CorpusSpecError, load_spec
from .corpus import (MIN_SENTENCE_TOKENS, RE_SENT_SPLIT, StreamingCorpus,
                     sha256_of, write_manifest)
from .normalize import PRESETS, Normalizer

log = logging.getLogger("arabemb.paired")


def _key(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=12).hexdigest()


def iter_paired(path, primary: Normalizer, secondary: Normalizer,
                dedup: set | None, dedup_secondary: set | None,
                audit: Counter) -> Iterator[tuple[list[str], list[str]]]:
    """Yield ``(primary_tokens, secondary_tokens)`` for every accepted sentence.

    Mirrors :func:`arabemb.corpus.iter_sentences` on the primary arm exactly.
    """
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            for chunk in RE_SENT_SPLIT.split(raw_line):
                if not chunk or not chunk.strip():
                    continue
                clean = primary(chunk)
                if not primary.keep(clean):
                    continue
                tokens = clean.split()
                if len(tokens) < MIN_SENTENCE_TOKENS:
                    continue
                other = secondary(chunk)
                if dedup is not None:
                    key = _key(clean)
                    if key in dedup:
                        other_key = _key(other)
                        if other_key not in dedup_secondary:
                            # same bare text, different diacritics: an
                            # independent build keeps it in the secondary arm
                            dedup_secondary.add(other_key)
                            audit["duplicates_differing_only_in_secondary"] += 1
                        continue
                    dedup.add(key)
                    dedup_secondary.add(_key(other))
                other_tokens = other.split()
                if not secondary.keep(other):
                    audit["sentences_secondary_filter_would_drop"] += 1
                    audit["tokens_secondary_filter_would_drop"] += len(tokens)
                if len(other_tokens) != len(tokens):
                    audit["sentences_with_different_token_count"] += 1
                    audit["secondary_minus_primary_tokens"] += len(other_tokens) - len(tokens)
                yield tokens, other_tokens


def build_paired(
    spec_path: Path,
    out_prefix: Path,
    primary: str = "noshakl",
    secondary: str = "shakl",
    deduplicate: bool = True,
    limit_sentences: int | None = None,
    token_budget: int | None = None,
    budget_mode: str = "proportional",
    budget_seed: int = 42,
) -> dict:
    """Write ``<out_prefix>.<primary>.txt`` and ``<out_prefix>.<secondary>.txt``."""
    root, sources = load_spec(spec_path)
    norm_a, norm_b = Normalizer(PRESETS[primary]), Normalizer(PRESETS[secondary])
    # reused for the budget allocation and the seeded file order only
    plan = StreamingCorpus(sources, norm_a, deduplicate=deduplicate,
                           limit_sentences=limit_sentences, token_budget=token_budget,
                           budget_mode=budget_mode, budget_seed=budget_seed)
    allocations = plan.allocations()
    out_a = Path(f"{out_prefix}.{primary}.txt")
    out_b = Path(f"{out_prefix}.{secondary}.txt")
    out_a.parent.mkdir(parents=True, exist_ok=True)

    dedup = set() if deduplicate else None
    dedup_b = set() if deduplicate else None
    audit: Counter = Counter()
    stats: dict[str, dict] = {}
    started = time.time()
    emitted = tok_a = tok_b = 0
    stop = False
    with open(out_a, "w", encoding="utf-8") as sink_a, \
            open(out_b, "w", encoding="utf-8") as sink_b:
        for source in sources:
            budget = allocations[source.name]
            n_sent = n_tok = n_tok_b = files_used = 0
            truncated = False
            for path in plan._ordered_paths(source):
                if budget is not None and n_tok >= budget:
                    break
                files_used += 1
                for tokens, other in iter_paired(path, norm_a, norm_b, dedup,
                                                 dedup_b, audit):
                    sink_a.write(" ".join(tokens) + "\n")
                    sink_b.write(" ".join(other) + "\n")
                    n_sent += 1
                    n_tok += len(tokens)
                    n_tok_b += len(other)
                    emitted += 1
                    if budget is not None and n_tok >= budget:
                        truncated = True
                        break
                    if limit_sentences and emitted >= limit_sentences:
                        stop = True
                        break
                if stop:
                    break
            stats[source.name] = {
                "sentences": n_sent, "tokens": n_tok, "tokens_secondary": n_tok_b,
                "genre": source.genre, "files_available": len(source.paths),
                "files_used": files_used, "token_budget": budget,
                "truncated_mid_file": truncated,
            }
            tok_a += n_tok
            tok_b += n_tok_b
            if stop:
                break
    if emitted == 0:
        raise CorpusSpecError(f"{out_a} is empty: every candidate sentence was filtered out")

    pairing = {
        "decisions_taken_on": primary,
        "sentences": emitted,
        "tokens": {primary: tok_a, secondary: tok_b},
        **{k: int(audit.get(k, 0)) for k in (
            "sentences_secondary_filter_would_drop",
            "tokens_secondary_filter_would_drop",
            "duplicates_differing_only_in_secondary",
            "sentences_with_different_token_count",
            "secondary_minus_primary_tokens")},
        "_note": (
            "sentences_secondary_filter_would_drop: accepted sentences whose "
            f"{secondary} form fails the Arabic-letter-ratio filter (an "
            "independent build drops them from that arm). "
            "duplicates_differing_only_in_secondary: sentences removed as "
            f"duplicates whose {secondary} form was new (an independent build "
            "keeps them in that arm). secondary_minus_primary_tokens: tokens "
            f"present only in the {secondary} form, e.g. a stand-alone diacritic."
        ),
    }
    common = {
        "deduplicate": deduplicate, "token_budget": token_budget,
        "budget_mode": budget_mode if token_budget else None,
        "budget_seed": budget_seed if token_budget else None,
        "sentences": emitted, "built_by": "arabemb.paired",
        "elapsed_seconds": round(time.time() - started, 2), "pairing": pairing,
    }
    manifests = {}
    for preset, path, total, tok_key, other in (
            (primary, out_a, tok_a, "tokens", out_b),
            (secondary, out_b, tok_b, "tokens_secondary", out_a)):
        manifest = {
            "output": str(path), "output_sha256": sha256_of(path), "preset": preset,
            "normalizer": PRESETS[preset].as_dict(), **common, "tokens": total,
            "paired_with": str(other),
            "sources": [{
                "name": s.name, "genre": s.genre, "license": s.license,
                "files": [str(p.relative_to(root)) if root in p.parents else str(p)
                          for p in s.paths],
                "stats": {**{k: v for k, v in stats.get(s.name, {}).items()
                             if k not in ("tokens", "tokens_secondary")},
                          "tokens": stats.get(s.name, {}).get(tok_key, 0)},
            } for s in sources],
        }
        write_manifest(path.with_suffix(path.suffix + ".manifest.json"), manifest)
        manifests[preset] = manifest
    log.info("wrote %s and %s: %d paired sentences, %d / %d tokens",
             out_a, out_b, emitted, tok_a, tok_b)
    return manifests


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--out-prefix", type=Path, required=True,
                        help="e.g. build_rev/news -> build_rev/news.noshakl.txt, "
                             "build_rev/news.shakl.txt")
    parser.add_argument("--primary", choices=sorted(PRESETS), default="noshakl")
    parser.add_argument("--secondary", choices=sorted(PRESETS), default="shakl")
    parser.add_argument("--no-dedup", action="store_true")
    parser.add_argument("--limit-sentences", type=int, default=None)
    parser.add_argument("--token-budget", type=int, default=None)
    parser.add_argument("--budget-mode", choices=("proportional", "equal", "weight"),
                        default="proportional")
    parser.add_argument("--budget-seed", type=int, default=42)
    parser.add_argument("--same-as", type=Path, default=None,
                        help="manifest of an existing corpus the PRIMARY output "
                             "must equal byte for byte; exits 3 if it does not")
    args = parser.parse_args(argv)
    logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        level=logging.INFO)
    try:
        manifests = build_paired(
            args.spec, args.out_prefix, primary=args.primary, secondary=args.secondary,
            deduplicate=not args.no_dedup, limit_sentences=args.limit_sentences,
            token_budget=args.token_budget, budget_mode=args.budget_mode,
            budget_seed=args.budget_seed)
    except CorpusSpecError as exc:
        log.error("%s", exc)
        raise SystemExit(2)
    print(json.dumps(manifests[args.primary]["pairing"], ensure_ascii=False, indent=2))
    if args.same_as:
        want = json.loads(args.same_as.read_text(encoding="utf-8"))["output_sha256"]
        got = manifests[args.primary]["output_sha256"]
        if want != got:
            log.error("primary arm differs from %s (sha256 %s != %s)",
                      args.same_as, got[:12], want[:12])
            raise SystemExit(3)
        log.info("primary arm is byte-identical to %s", args.same_as)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Streaming corpus construction and iteration.

The previous pipeline read a 4.3 GB corpus into a Python list of lists of
strings before calling gensim, which needs tens of gigabytes of RAM.  Every
reader here is a *re-iterable generator* (gensim needs several passes), so
memory use is bounded by one sentence.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Sequence

from .normalize import Normalizer, NormalizerConfig

log = logging.getLogger(__name__)

# Sentence boundaries, applied BEFORE punctuation is stripped.  Without this
# step a whole book becomes one "sentence" and gensim silently chops it every
# 10 000 tokens at arbitrary positions, letting context windows span unrelated
# passages.
RE_SENT_SPLIT = re.compile(r"(?<=[\.\!\?؟؛۔])\s+|\n+")

MIN_SENTENCE_TOKENS = 3


def iter_sentences(
    path: os.PathLike | str,
    normalizer: Normalizer,
    dedup: set[str] | None = None,
) -> Iterator[list[str]]:
    """Yield normalised token lists from one text file."""
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            for chunk in RE_SENT_SPLIT.split(raw_line):
                if not chunk or not chunk.strip():
                    continue
                clean = normalizer(chunk)
                if not normalizer.keep(clean):
                    continue
                tokens = clean.split()
                if len(tokens) < MIN_SENTENCE_TOKENS:
                    continue
                if dedup is not None:
                    key = hashlib.blake2b(
                        clean.encode("utf-8"), digest_size=12
                    ).hexdigest()
                    if key in dedup:
                        continue
                    dedup.add(key)
                yield tokens


@dataclass
class CorpusSource:
    """One named constituent of the corpus (e.g. a lexicon, a news archive)."""

    name: str
    paths: list[Path]
    genre: str = "unspecified"          # lexicon | news | religious | books
    license: str = "unspecified"        # recorded for the data-availability note
    optional: bool = False              # a miss is a warning, not an error
    weight: float = 1.0                 # share of the budget under mode="weight"
    patterns: list[str] = field(default_factory=list)   # for diagnostics

    @classmethod
    def from_spec(cls, spec: dict, root: Path) -> "CorpusSource":
        paths: list[Path] = []
        for pattern in spec["paths"]:
            target = root / pattern
            if any(ch in pattern for ch in "*?["):
                paths.extend(sorted(p for p in target.parent.glob(target.name)
                                    if p.is_file()))
            elif target.is_file():
                paths.append(target)
        return cls(
            name=spec["name"],
            paths=paths,
            genre=spec.get("genre", "unspecified"),
            license=spec.get("license", "unspecified"),
            optional=bool(spec.get("optional", False)),
            weight=float(spec.get("weight", 1.0)),
            patterns=[str(root / p) for p in spec["paths"]],
        )


class StreamingCorpus:
    """Re-iterable, memory-bounded view over a set of :class:`CorpusSource`.

    Two notes on how the per-source statistics should be read.

    *Attribution is order-dependent.* With deduplication on, a sentence is
    credited to whichever source emitted it first, so ``stats`` reports each
    source's **unique contribution given the sources before it**, not its
    standalone size. A source can legitimately report zero: in a corpus of
    classical Islamic books, the Qur'anic text is quoted verbatim often enough
    that a separate Qur'an source adds nothing new.

    *Token budgets are what make compositions comparable.* Without one, a
    composition that happens to include a large source is compared against a
    small one, and any difference in the resulting embeddings is a difference
    in corpus size rather than in genre. ``token_budget`` caps the total and
    allocates it across sources, sampling **whole files** in a seeded random
    order so that the sample is not the alphabetically first documents.
    """

    def __init__(
        self,
        sources: Sequence[CorpusSource],
        normalizer: Normalizer,
        deduplicate: bool = True,
        limit_sentences: int | None = None,
        token_budget: int | None = None,
        budget_mode: str = "proportional",
        budget_seed: int = 42,
    ) -> None:
        self.sources = list(sources)
        self.normalizer = normalizer
        self.deduplicate = deduplicate
        self.limit_sentences = limit_sentences
        self.token_budget = token_budget
        self.budget_mode = budget_mode
        self.budget_seed = budget_seed
        self.stats: dict[str, dict] = {}

    # -- budgeting --------------------------------------------------------- #
    def _source_bytes(self, source: CorpusSource) -> int:
        return sum(p.stat().st_size for p in source.paths)

    def allocations(self) -> dict[str, int | None]:
        """Token budget per source. ``None`` everywhere when unbudgeted."""
        if not self.token_budget:
            return {s.name: None for s in self.sources}
        if self.budget_mode == "equal":
            share = self.token_budget // max(1, len(self.sources))
            return {s.name: share for s in self.sources}
        if self.budget_mode == "weight":
            # Explicit shares declared per source in the spec. This is how a
            # genre-balanced composition is expressed: proportional allocation
            # reproduces whatever imbalance the raw collection happens to have,
            # which on this data makes a "mixed" corpus 91% books.
            total_weight = sum(s.weight for s in self.sources) or 1.0
            return {s.name: int(self.token_budget * s.weight / total_weight)
                    for s in self.sources}
        sizes = {s.name: self._source_bytes(s) for s in self.sources}
        total = sum(sizes.values()) or 1
        # Byte size is a good proxy for token count within a single script.
        return {name: int(self.token_budget * size / total)
                for name, size in sizes.items()}

    def _ordered_paths(self, source: CorpusSource) -> list[Path]:
        """Files in a seeded random order, so a truncated source is a sample."""
        if self.token_budget is None or len(source.paths) < 2:
            return list(source.paths)
        paths = list(source.paths)
        random.Random(f"{self.budget_seed}:{source.name}").shuffle(paths)
        return paths

    def __iter__(self) -> Iterator[list[str]]:
        dedup: set[str] | None = set() if self.deduplicate else None
        allocations = self.allocations()
        emitted = 0
        for source in self.sources:
            budget = allocations[source.name]
            n_sent = n_tok = 0
            files_used = 0
            truncated_mid_file = False
            for path in self._ordered_paths(source):
                if budget is not None and n_tok >= budget:
                    break
                files_used += 1
                for tokens in iter_sentences(path, self.normalizer, dedup):
                    yield tokens
                    n_sent += 1
                    n_tok += len(tokens)
                    emitted += 1
                    if budget is not None and n_tok >= budget:
                        truncated_mid_file = True
                        break
                    if self.limit_sentences and emitted >= self.limit_sentences:
                        self._record(source, n_sent, n_tok, files_used,
                                     budget, truncated_mid_file)
                        return
                if self.limit_sentences and emitted >= self.limit_sentences:
                    self._record(source, n_sent, n_tok, files_used,
                                 budget, truncated_mid_file)
                    return
            self._record(source, n_sent, n_tok, files_used, budget,
                         truncated_mid_file)

    def _record(self, source: CorpusSource, n_sent: int, n_tok: int,
                files_used: int, budget: int | None,
                truncated_mid_file: bool) -> None:
        self.stats[source.name] = {
            "sentences": n_sent,
            "tokens": n_tok,
            "genre": source.genre,
            "files_available": len(source.paths),
            "files_used": files_used,
            "token_budget": budget,
            "truncated_mid_file": truncated_mid_file,
        }

    # -- provenance -------------------------------------------------------- #
    def profile(self, top_k: int = 0) -> dict:
        """Single pass that records the statistics the paper has to report."""
        counter: Counter[str] = Counter()
        n_sent = n_tok = 0
        for tokens in self:
            n_sent += 1
            n_tok += len(tokens)
            counter.update(tokens)
        summary = {
            "sentences": n_sent,
            "tokens": n_tok,
            "types": len(counter),
            "type_token_ratio": round(len(counter) / n_tok, 6) if n_tok else 0.0,
            "hapax_types": sum(1 for c in counter.values() if c == 1),
            "per_source": self.stats,
            "normalizer": self.normalizer.cfg.as_dict(),
        }
        if top_k:
            summary["most_frequent"] = counter.most_common(top_k)
        return summary


class LineSentenceCorpus:
    """Re-iterable reader over an already-normalised one-sentence-per-line file."""

    def __init__(self, path: os.PathLike | str, limit: int | None = None) -> None:
        self.path = Path(path)
        self.limit = limit

    def __iter__(self) -> Iterator[list[str]]:
        with open(self.path, "r", encoding="utf-8") as handle:
            for i, line in enumerate(handle):
                if self.limit is not None and i >= self.limit:
                    return
                tokens = line.split()
                if tokens:
                    yield tokens


def sha256_of(path: os.PathLike | str, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def write_manifest(path: os.PathLike | str, payload: dict) -> None:
    Path(path).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

# -*- coding: utf-8 -*-
"""Cumulative-frequency bookkeeping for incremental updates.

``gensim``'s ``build_vocab(update=True)`` applies ``min_count`` to the
increment *alone*.  A word seen six times in the base corpus and six times in
an increment therefore never enters the vocabulary, although a model retrained
on the union admits it.  On the paper's data this loses 22% of the vocabulary
the retrained model has.

The fix is to threshold on the frequency accumulated over every corpus the
model has seen.  That needs one piece of state gensim throws away: the counts
of the words that were *below* the threshold.  This module keeps them in a
sidecar next to the model (``<model>.pending.json.gz``) and, optionally,
recovers the earlier sentences of a word at the moment it graduates so that
its vector is trained on all of its occurrences and not only the latest ones.
"""

from __future__ import annotations

import gzip
import json
from collections import Counter
from pathlib import Path
from typing import Iterable, Iterator

SCHEMA = "arabemb/pending/1"


def pending_path(model_path: Path) -> Path:
    return Path(str(model_path) + ".pending.json.gz")


def count_tokens(corpus_path: Path, limit: int | None = None) -> tuple[Counter, int, int]:
    """Return ``(counts, sentences, tokens)`` for a one-sentence-per-line file."""
    counts: Counter = Counter()
    sentences = tokens = 0
    with open(corpus_path, "r", encoding="utf-8") as handle:
        for i, line in enumerate(handle):
            if limit is not None and i >= limit:
                break
            parts = line.split()
            if parts:
                counts.update(parts)
                sentences += 1
                tokens += len(parts)
    return counts, sentences, tokens


def bootstrap(vocabulary, history: Iterable[Path]) -> Counter:
    """Sub-threshold counts for a model that was trained without a sidecar.

    ``vocabulary`` is anything supporting ``in`` (``model.wv.key_to_index``).
    ``history`` is every corpus the model has been trained on so far.
    """
    pending: Counter = Counter()
    for path in history:
        counts, _, _ = count_tokens(Path(path))
        for word, n in counts.items():
            if word not in vocabulary:
                pending[word] += n
    return pending


def save(model_path: Path, pending: Counter, min_count: int,
         history: list[str]) -> Path:
    path = pending_path(model_path)
    payload = {
        "schema": SCHEMA,
        "min_count": int(min_count),
        "history": [str(p) for p in history],
        "types": len(pending),
        "tokens": int(sum(pending.values())),
        "counts": dict(pending),
    }
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False)
    return path


def load(model_path: Path) -> dict | None:
    path = pending_path(model_path)
    if not path.exists():
        return None
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    payload["counts"] = Counter(payload["counts"])
    return payload


def split_increment(
    increment: Counter, vocabulary, pending: Counter, min_count: int
) -> tuple[dict, set, Counter]:
    """Decide, per word of an increment, what cumulative thresholding does.

    Returns ``(frequencies, graduating, new_pending)`` where

    * ``frequencies`` is what to hand to ``build_vocab_from_freq(update=True)``:
      the increment count for words already in the vocabulary, the *cumulative*
      count for words that cross the threshold now;
    * ``graduating`` is the set of words admitted by this update;
    * ``new_pending`` is the carried table after the update.
    """
    frequencies: dict[str, int] = {}
    graduating: set[str] = set()
    new_pending = Counter(pending)
    for word, n in increment.items():
        if word in vocabulary:
            frequencies[word] = n
            continue
        total = pending.get(word, 0) + n
        if total >= min_count:
            frequencies[word] = total
            graduating.add(word)
            new_pending.pop(word, None)
        else:
            new_pending[word] = total
    return frequencies, graduating, new_pending


def select_replay(history: Iterable[Path], words: set, out_path: Path) -> tuple[int, int]:
    """Write every earlier sentence containing one of ``words`` to ``out_path``.

    One sequential read of the history, no training.  Returns
    ``(sentences, tokens)``.
    """
    sentences = tokens = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as sink:
        if words:
            for path in history:
                with open(path, "r", encoding="utf-8") as handle:
                    for line in handle:
                        parts = line.split()
                        if parts and not words.isdisjoint(parts):
                            sink.write(line if line.endswith("\n") else line + "\n")
                            sentences += 1
                            tokens += len(parts)
    return sentences, tokens


def select_random(history: Iterable[Path], target_tokens: int, out_path: Path,
                  seed: int = 0) -> tuple[int, int]:
    """Exposure-matched control for :func:`select_replay`.

    Writes earlier sentences chosen at random (each kept with the same
    probability, fixed ``seed``) so that their total is close to
    ``target_tokens``.  Two sequential reads of the history.
    """
    import random
    history = [Path(p) for p in history]
    total = 0
    for path in history:
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                total += len(line.split())
    keep = min(1.0, target_tokens / total) if total else 0.0
    rng = random.Random(seed)
    sentences = tokens = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as sink:
        for path in history:
            with open(path, "r", encoding="utf-8") as handle:
                for line in handle:
                    parts = line.split()
                    if parts and rng.random() < keep:
                        sink.write(line if line.endswith("\n") else line + "\n")
                        sentences += 1
                        tokens += len(parts)
    return sentences, tokens


class ChainCorpus:
    """Re-iterable concatenation of one-sentence-per-line files."""

    def __init__(self, paths: Iterable[Path], limit_last: int | None = None) -> None:
        self.paths = [Path(p) for p in paths]
        self.limit_last = limit_last

    def __iter__(self) -> Iterator[list[str]]:
        for position, path in enumerate(self.paths):
            last = position == len(self.paths) - 1
            with open(path, "r", encoding="utf-8") as handle:
                for i, line in enumerate(handle):
                    if last and self.limit_last is not None and i >= self.limit_last:
                        break
                    tokens = line.split()
                    if tokens:
                        yield tokens

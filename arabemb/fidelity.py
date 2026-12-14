# -*- coding: utf-8 -*-
"""Agreement of an updated model with a model retrained on everything.

Stability (does an update keep what the model had?) and fidelity (does the
updated model look like one retrained on all the text?) are different
questions.  This module holds the fidelity side and the bookkeeping that
predicts, without training, which words each update rule admits.

Fixed sets, stated once
-----------------------
* **Anchors** (top-5000 agreement): the 5,000 most frequent types of the
  *reference* that the compared model also has; they are the Procrustes
  fitting set, the scored words and the neighbour candidates at once, and a
  word is never its own neighbour.
* **Pool** (kept / recovered words): the 50,000 most frequent reference types
  that the per-increment chain has.  Every model compared for one stream order
  is scored against the same pool.
* **Kept words**: reference types the per-increment chain has.
  **Recovered words**: types of the model that the per-increment chain lacks.
  Up to 5,000 of each are scored (seeded sample).
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from .drift import drift_report, neighbour_agreement


def simulate_rules(base_vocabulary, base_pending: Counter,
                   increments: list[Counter], min_count: int) -> dict:
    """Which words each thresholding rule admits at each update, by counting.

    No training is involved: admission depends on frequencies only, so the
    result holds for every seed and every learning-rate schedule.
    """
    inc_vocab = set(base_vocabulary)
    cum_vocab = set(base_vocabulary)
    pending = Counter(base_pending)
    cum_first: dict[str, int] = {}       # word -> update at which cumulative admits it
    inc_first: dict[str, int] = {}
    seen_before: dict[str, int] = {}     # occurrences before the admitting update
    versions = []
    for step, counts in enumerate(increments, start=1):
        inc_new = {w for w, n in counts.items() if n >= min_count and w not in inc_vocab}
        cum_new, alone = set(), 0
        for w, n in counts.items():
            if w in cum_vocab:
                continue
            total = pending.get(w, 0) + n
            if total >= min_count:
                cum_new.add(w)
                seen_before[w] = pending.get(w, 0)
                alone += n >= min_count
                pending.pop(w, None)
            else:
                pending[w] = total
        for w in inc_new:
            inc_first[w] = step
        for w in cum_new:
            cum_first[w] = step
        inc_vocab |= inc_new
        cum_vocab |= cum_new
        # admitted earlier by the cumulative rule only, now reaching the
        # threshold inside one increment: the per-increment rule catches up
        caught_up = sum(1 for w in inc_new if cum_first.get(w, step) < step)
        versions.append({
            "update": step,
            "per_increment": {"admitted": len(inc_new), "vocabulary": len(inc_vocab)},
            "cumulative": {
                "admitted": len(cum_new), "vocabulary": len(cum_vocab),
                "admitted_by_increment_alone": int(alone),
                "admitted_only_by_cumulative_count": len(cum_new) - int(alone),
                "pending_types_after": len(pending),
            },
            "per_increment_catches_up_on_earlier_cumulative_only": caught_up,
            "gap_cumulative_minus_per_increment": len(cum_vocab) - len(inc_vocab),
        })
    return {"min_count": min_count, "base_vocabulary": len(set(base_vocabulary)),
            "versions": versions, "per_increment_vocabulary": inc_vocab,
            "cumulative_vocabulary": cum_vocab, "cumulative_admitted_at": cum_first,
            "per_increment_admitted_at": inc_first, "seen_before_admission": seen_before}


class Overlay:
    """A KeyedVectors look-alike with some vectors replaced."""

    def __init__(self, kv, replacement: dict) -> None:
        self._kv, self._rep = kv, replacement
        self.key_to_index, self.index_to_key = kv.key_to_index, kv.index_to_key

    def __getitem__(self, word):
        got = self._rep.get(word)
        return got if got is not None else self._kv[word]

    def __len__(self) -> int:
        return len(self._kv)


def initial_vectors(kv, words: list[str], seed: int) -> dict:
    """The exact vectors gensim gave these words when it admitted them.

    ``gensim.models.keyedvectors.prep_vectors`` draws the whole matrix from
    ``numpy.random.default_rng(seed)`` -- uniform on [-1, 1) divided by the
    dimension -- and copies the existing rows over it, so a word admitted at
    row *i* starts from row *i* of that stream whatever the size of the
    vocabulary at the time.  Rows never move afterwards, which makes the
    starting point of every admitted word recoverable from the final model.
    """
    rng = np.random.default_rng(seed=seed)
    block = rng.random((len(kv.index_to_key), int(kv.vector_size)), dtype=np.float32)
    block *= 2.0
    block -= 1.0
    block /= int(kv.vector_size)
    return {w: block[kv.key_to_index[w]].copy() for w in words}


def movement(kv, start: dict) -> dict | None:
    """How far words moved from their starting vectors."""
    if not start:
        return None
    words = list(start)
    now = np.asarray([kv[w] for w in words], dtype=np.float32)
    then = np.asarray([start[w] for w in words], dtype=np.float32)
    cos = np.sum(now * then, axis=1) / (
        np.linalg.norm(now, axis=1) * np.linalg.norm(then, axis=1) + 1e-12)
    ratio = np.linalg.norm(now, axis=1) / (np.linalg.norm(then, axis=1) + 1e-12)
    return {"n": len(words),
            "cosine_with_initial_vector": _quantiles(cos),
            "norm_over_initial_norm": _quantiles(ratio)}


def _norms(kv, words: list[str]) -> dict | None:
    if not words:
        return None
    norms = np.linalg.norm(np.asarray([kv[w] for w in words], dtype=np.float32), axis=1)
    return {"n": len(words), "median": float(np.median(norms)),
            "p05": float(np.percentile(norms, 5)), "p95": float(np.percentile(norms, 95))}


def _quantiles(values) -> dict | None:
    v = np.asarray(list(values), dtype=float)
    if not len(v):
        return None
    return {"n": int(len(v)), "min": float(v.min()), "p25": float(np.percentile(v, 25)),
            "median": float(np.median(v)), "p75": float(np.percentile(v, 75)),
            "max": float(v.max()), "mean": float(v.mean())}


def fidelity(ref, kv, per_increment_vocabulary: set, pool_size: int = 50_000,
             exposures: dict | None = None, seed: int | None = None,
             base_vocabulary=None) -> dict:
    """Score ``kv`` against the retrained reference ``ref``."""
    ref_vocab, vocab = set(ref.key_to_index), set(kv.key_to_index)
    pool = [w for w in ref.index_to_key if w in per_increment_vocabulary
            and w in vocab][:pool_size]
    kept = [w for w in ref.index_to_key if w in per_increment_vocabulary and w in vocab]
    recovered = [w for w in ref.index_to_key
                 if w in vocab and w not in per_increment_vocabulary]
    top = drift_report(ref, kv)
    anchors = [w for w in ref.index_to_key if w in kv.key_to_index][:5000]
    row = {
        "vocabulary": len(vocab), "in_reference": len(vocab & ref_vocab),
        "recall": round(len(vocab & ref_vocab) / len(ref_vocab), 4),
        "missing": len(ref_vocab - vocab), "not_in_reference": len(vocab - ref_vocab),
        "top5000_jaccard@10": top.get("neighbourhood_jaccard@10_mean"),
        "top5000_aligned_cosine": top.get("aligned_cosine_mean"),
        "anchors": len(anchors),
        "anchors_are_reference_top5000": anchors == list(ref.index_to_key[:5000]),
        "pool": len(pool),
        "kept_words": neighbour_agreement(ref, kv, kept, pool_words=pool),
        "kept_count": len(kept),
        "norms": {"kept": _norms(kv, kept[:20000]),
                  "kept_in_reference": _norms(ref, kept[:20000])},
    }
    if seed is not None and base_vocabulary is not None:
        # words the per-increment rule itself admitted during the chain
        newcomers = [w for w in kept if w not in base_vocabulary]
        if newcomers:
            row["movement_of_words_admitted_by_the_increment_rule"] = movement(
                kv, initial_vectors(kv, newcomers, seed))
    if recovered:
        row["recovered_count"] = len(recovered)
        row["recovered_words"] = neighbour_agreement(ref, kv, recovered, pool_words=pool)
        row["norms"]["recovered"] = _norms(kv, recovered)
        row["norms"]["recovered_in_reference"] = _norms(ref, recovered)
        if seed is not None:
            start = initial_vectors(kv, recovered, seed)
            blank = Overlay(kv, start)
            row["recovered_words_if_untrained"] = neighbour_agreement(
                ref, blank, recovered, pool_words=pool)
            row["norms"]["recovered_at_initialisation"] = _norms(blank, recovered)
            row["movement_of_recovered_words"] = movement(kv, start)
        counts = [int(ref.get_vecattr(w, "count")) for w in recovered]
        row["recovered_frequency_in_union"] = _quantiles(counts)
        if exposures:
            seen = [exposures.get(w, 0) for w in recovered]
            row["recovered_trained_occurrences"] = _quantiles(seen)
            order = np.argsort(seen, kind="stable")
            half = len(order) // 2
            if half >= 50:
                low = [recovered[i] for i in order[:half]]
                high = [recovered[i] for i in order[half:]]
                row["recovered_words_less_trained_half"] = {
                    "trained_occurrences": _quantiles(exposures.get(w, 0) for w in low),
                    **neighbour_agreement(ref, kv, low, pool_words=pool)}
                row["recovered_words_more_trained_half"] = {
                    "trained_occurrences": _quantiles(exposures.get(w, 0) for w in high),
                    **neighbour_agreement(ref, kv, high, pool_words=pool)}
    return row

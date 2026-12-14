# -*- coding: utf-8 -*-
"""Measuring how much an incremental update moves the embedding space.

An incremental-update contribution is only meaningful if the *cost* of the
update is quantified.  Two spaces trained (or continued) separately are only
comparable up to an orthogonal transformation, so raw cosine differences
between versions are not interpretable.  We therefore

1. restrict to the shared vocabulary,
2. solve the orthogonal Procrustes problem to align the new space to the old,
3. report both a geometric measure (mean aligned cosine displacement) and a
   topological one (Jaccard overlap of the k nearest neighbours), the latter
   being invariant to rotation and therefore the more honest of the two.
"""

from __future__ import annotations

import numpy as np


def procrustes_align(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return the orthogonal matrix ``R`` minimising ``||source @ R - target||_F``."""
    u, _, vt = np.linalg.svd(source.T @ target)
    return u @ vt


def _unit(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def neighbours(matrix: np.ndarray, k: int, block: int = 512) -> np.ndarray:
    """Indices of the ``k`` nearest neighbours of every row, by cosine."""
    unit = _unit(matrix)
    out = np.empty((unit.shape[0], k), dtype=np.int32)
    for start in range(0, unit.shape[0], block):
        stop = min(start + block, unit.shape[0])
        sims = unit[start:stop] @ unit.T
        for row in range(stop - start):
            sims[row, start + row] = -np.inf          # exclude self
        out[start:stop] = np.argpartition(-sims, k, axis=1)[:, :k]
    return out


def drift_report(
    old_kv, new_kv, k: int = 10, max_words: int = 5000
) -> dict:
    """Compare two ``KeyedVectors`` instances over their shared vocabulary."""
    shared = [w for w in old_kv.index_to_key if w in new_kv.key_to_index]
    shared = shared[:max_words]                      # index order == frequency order
    if len(shared) < k + 2:
        return {"shared_vocabulary": len(shared), "error": "shared vocabulary too small"}

    old = np.asarray([old_kv[w] for w in shared], dtype=np.float64)
    new = np.asarray([new_kv[w] for w in shared], dtype=np.float64)

    rotation = procrustes_align(new, old)
    aligned = new @ rotation

    cos = np.sum(_unit(aligned) * _unit(old), axis=1)

    nn_old = neighbours(old, k)
    nn_new = neighbours(aligned, k)
    jaccard = np.array([
        len(set(a) & set(b)) / len(set(a) | set(b))
        for a, b in zip(nn_old, nn_new)
    ])

    return {
        "shared_vocabulary": len(shared),
        "new_words": len(new_kv) - len(set(old_kv.index_to_key) & set(new_kv.key_to_index)),
        "removed_words": len(old_kv) - len(set(old_kv.index_to_key) & set(new_kv.key_to_index)),
        "aligned_cosine_mean": float(cos.mean()),
        "aligned_cosine_p05": float(np.percentile(cos, 5)),
        f"neighbourhood_jaccard@{k}_mean": float(jaccard.mean()),
        f"neighbourhood_jaccard@{k}_p05": float(np.percentile(jaccard, 5)),
        "stability_interpretation": (
            "jaccard near 1.0 = neighbourhoods preserved. There is no fixed "
            "threshold: read the value against the seed-variance floor and "
            "the no-new-text control measured with the same protocol"
        ),
    }


def neighbour_agreement(
    kv_a, kv_b, queries: list[str] | None = None, pool: int = 50_000,
    k: int = 10, max_queries: int = 5000, seed: int = 42, block: int = 512,
    pool_words: list[str] | None = None,
) -> dict:
    """Do two models give the same words the same neighbours?

    Unlike :func:`drift_report` this compares arbitrary ``queries`` (not only
    the most frequent words) and needs no alignment: each query's ``k`` nearest
    neighbours are found inside each model's own space, among the ``pool`` most
    frequent shared words, and the two neighbour sets are compared.
    """
    if pool_words is not None:      # a fixed pool keeps several comparisons comparable
        candidates = [w for w in pool_words
                      if w in kv_a.key_to_index and w in kv_b.key_to_index]
    else:
        shared = [w for w in kv_a.index_to_key if w in kv_b.key_to_index]
        candidates = shared[:pool]
    if queries is None:
        queries = candidates
    queries = [w for w in queries if w in kv_a.key_to_index and w in kv_b.key_to_index]
    if len(queries) > max_queries:
        rng = np.random.default_rng(seed)
        queries = [queries[i] for i in sorted(
            rng.choice(len(queries), size=max_queries, replace=False))]
    if len(candidates) < k + 2 or not queries:
        return {"queries": len(queries), "pool": len(candidates),
                "error": "not enough shared words"}
    position = {w: i for i, w in enumerate(candidates)}

    def top(kv) -> np.ndarray:
        unit = _unit(np.asarray([kv[w] for w in candidates], dtype=np.float32))
        q = _unit(np.asarray([kv[w] for w in queries], dtype=np.float32))
        out = np.empty((len(queries), k), dtype=np.int32)
        for start in range(0, len(queries), block):
            stop = min(start + block, len(queries))
            sims = q[start:stop] @ unit.T
            for row in range(stop - start):
                own = position.get(queries[start + row])
                if own is not None:
                    sims[row, own] = -np.inf
            out[start:stop] = np.argpartition(-sims, k, axis=1)[:, :k]
        return out

    a, b = top(kv_a), top(kv_b)
    jaccard = np.array([len(set(x) & set(y)) / len(set(x) | set(y))
                        for x, y in zip(a, b)])
    return {
        "queries": len(queries),
        "pool": len(candidates),
        f"jaccard@{k}_mean": float(jaccard.mean()),
        f"jaccard@{k}_p05": float(np.percentile(jaccard, 5)),
        f"jaccard@{k}_median": float(np.median(jaccard)),
    }

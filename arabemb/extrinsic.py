# -*- coding: utf-8 -*-
"""Document classification with stored per-document predictions.

The paper's sentiment column is a 5-fold cross-validated macro-F1.  To say
whether two models differ, the predictions have to be compared document by
document, so this version keeps them: the folds are fixed by the seed, each
document is predicted once by the fold that did not train on it, and the
prediction string is stored with the score.  :func:`paired_bootstrap` then
resamples documents to put an interval on the difference between two models.

Protocol (unchanged from ``scripts/eval_all.py``): a document is the mean of
the unit vectors of its in-vocabulary tokens; out-of-vocabulary tokens are
ignored; logistic regression with scikit-learn defaults (L2, C=1, lbfgs) and
``max_iter=2000``; ``StratifiedKFold(5, shuffle=True, random_state=seed)``.
A document with no known token is represented by the zero vector (the earlier
script dropped it; with reviews of ten tokens or more none occurs, and the
count is reported).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np


def load_documents(folder: Path) -> tuple[list[list[str]], list[str], str]:
    """Tokens and labels in a fixed order, plus a digest identifying the sample."""
    docs, labels = [], []
    digest = hashlib.sha256()
    for label_dir in sorted(p for p in Path(folder).iterdir() if p.is_dir()):
        for doc in sorted(label_dir.glob("*.txt")):
            text = doc.read_text(encoding="utf-8", errors="replace")
            docs.append(text.split())
            labels.append(label_dir.name)
            digest.update(f"{label_dir.name}/{doc.name}\n".encode())
            digest.update(text.encode("utf-8"))
    return docs, labels, digest.hexdigest()


def _unit(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def classify(kv, docs: list[list[str]], labels: list[str], seed: int = 42,
             folds: int = 5, allowed: set | None = None) -> dict:
    """Cross-validated macro-F1 with one out-of-fold prediction per document.

    ``allowed`` restricts the tokens a model may use (e.g. to the vocabulary
    every compared model shares), which removes coverage as a difference.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.model_selection import StratifiedKFold

    index = kv.key_to_index
    unit = _unit(np.asarray(kv.vectors, dtype=np.float32))
    x = np.zeros((len(docs), unit.shape[1]), dtype=np.float32)
    seen = known = empty = 0
    for row, tokens in enumerate(docs):
        ids = [index[t] for t in tokens
               if t in index and (allowed is None or t in allowed)]
        seen += len(tokens)
        known += len(ids)
        if ids:
            x[row] = unit[ids].mean(axis=0)
        else:
            empty += 1
    classes = sorted(set(labels))
    y = np.asarray([classes.index(l) for l in labels])
    if len(classes) < 2:
        return {"error": "need at least two classes", "documents": len(docs)}
    predicted = np.full(len(docs), -1, dtype=int)
    fold_of = np.full(len(docs), -1, dtype=int)
    scores = []
    splitter = StratifiedKFold(folds, shuffle=True, random_state=seed)
    for number, (train, test) in enumerate(splitter.split(x, y)):
        clf = LogisticRegression(max_iter=2000, random_state=seed).fit(x[train], y[train])
        predicted[test] = clf.predict(x[test])
        fold_of[test] = number
        scores.append(f1_score(y[test], predicted[test], average="macro"))
    return {
        "documents": len(docs), "classes": classes, "folds": folds, "seed": seed,
        "empty_documents": empty,
        "token_coverage": round(known / max(1, seen), 4),
        "macro_f1_mean": round(float(np.mean(scores)), 4),
        "macro_f1_std": round(float(np.std(scores, ddof=1)), 4),
        "macro_f1_folds": [round(float(s), 4) for s in scores],
        "macro_f1_pooled": round(float(f1_score(y, predicted, average="macro")), 4),
        "gold": "".join(str(int(v)) for v in y),
        "predicted": "".join(str(int(v)) for v in predicted),
        "fold": "".join(str(int(v)) for v in fold_of),
    }


def macro_f1(gold: np.ndarray, predicted: np.ndarray, n_classes: int) -> float:
    scores = []
    for c in range(n_classes):
        tp = np.sum((gold == c) & (predicted == c))
        fp = np.sum((gold != c) & (predicted == c))
        fn = np.sum((gold == c) & (predicted != c))
        scores.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(scores))


def paired_bootstrap(gold: str, pred_a: str, pred_b: str, draws: int = 2000,
                     seed: int = 0) -> dict:
    """Interval for macro-F1(b) - macro-F1(a), resampling documents."""
    g = np.frombuffer(gold.encode(), dtype=np.uint8) - 48
    a = np.frombuffer(pred_a.encode(), dtype=np.uint8) - 48
    b = np.frombuffer(pred_b.encode(), dtype=np.uint8) - 48
    n_classes = int(g.max()) + 1
    rng = np.random.default_rng(seed)
    diffs = np.empty(draws)
    for i in range(draws):
        pick = rng.integers(0, len(g), size=len(g))
        diffs[i] = (macro_f1(g[pick], b[pick], n_classes)
                    - macro_f1(g[pick], a[pick], n_classes))
    return {"a": round(macro_f1(g, a, n_classes), 4), "b": round(macro_f1(g, b, n_classes), 4),
            "difference": round(macro_f1(g, b, n_classes) - macro_f1(g, a, n_classes), 4),
            "ci95": [round(float(np.percentile(diffs, 2.5)), 4),
                     round(float(np.percentile(diffs, 97.5)), 4)],
            "share_of_draws_above_zero": round(float((diffs > 0).mean()), 4),
            "draws": draws, "documents": int(len(g))}

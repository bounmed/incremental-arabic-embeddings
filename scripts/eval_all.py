#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate every model on every benchmark in eval/, one model load each.

Design decisions that matter for comparing 18 models fairly:

* **Per-item results are stored**, not just a score.  Models have different
  vocabularies, so "rho over the pairs this model covers" is computed on a
  different pair set for each model and is not comparable.  collect_finish.py
  recomputes every metric on the items ALL compared models cover.
* **In-vocabulary only.**  A subword model can synthesise a vector for any
  string; that is reported separately (``*_with_oov``) and never mixed into
  the main columns.
* **Folded lookup for the analogy and synonym sets.**  The benchmark of Allahim
  & Cherif is distributed in a folded orthography (hamzated alef written as
  bare alef, teh marbuta as heh, alef maqsura as yeh: القاهره for القاهرة).
  The corpora here are not folded, so a literal lookup misses most items and
  scores the rest against typos.  Each benchmark word is therefore mapped to
  the most frequent vocabulary type with the same folded form, and a predicted
  answer is correct when its folded form matches.
* **Classification is 5-fold cross-validated**, so each number comes with a
  spread and a 0.3-point difference is not read as a finding.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arabemb.evaluate import is_variant   # noqa: E402

DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
TATWEEL = "\u0640"
FOLD = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ة": "ه", "ى": "ي"})


def fold(word: str) -> str:
    return DIACRITICS.sub("", word).replace(TATWEEL, "").translate(FOLD)


GRID = re.compile(r"^(?P<comp>[a-z]+)\.(?P<arm>shakl|noshakl)\.(?P<arch>cbow|sg|fasttext_cbow|fasttext_sg)\.model\.kv$")


def unit(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return m / n


class Space:
    def __init__(self, path: Path) -> None:
        from gensim.models import KeyedVectors
        self.kv = KeyedVectors.load(str(path))
        self.index = self.kv.key_to_index
        self.words = self.kv.index_to_key
        self.unit = unit(np.asarray(self.kv.vectors, dtype=np.float32))
        self.subword = hasattr(self.kv, "vectors_ngrams")
        # folded form -> indices of every type sharing it, most frequent first
        self.folded: dict[str, list[int]] = {}
        for i, w in enumerate(self.words):
            self.folded.setdefault(fold(w), []).append(i)

    def lookup(self, w: str):
        """Index of the most frequent type with the same folded form, or None."""
        hits = self.folded.get(fold(w))
        return hits[0] if hits else None

    def has(self, w: str) -> bool:
        return w in self.index

    def any_vector(self, w: str):
        """In-vocabulary vector, or a subword-composed one if the model can."""
        if w in self.index:
            return self.unit[self.index[w]]
        if self.subword:
            try:
                v = np.asarray(self.kv.get_vector(w), dtype=np.float32)
                n = np.linalg.norm(v)
                return v / n if n else None
            except KeyError:
                return None
        return None


def spearman(gold, pred):
    from scipy.stats import spearmanr
    if len(gold) < 10:
        return None
    return round(float(spearmanr(gold, pred)[0]), 4)


def similarity(space: Space, path: Path) -> dict:
    gold, items, items_oov = [], [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        a, b, s = parts[0], parts[1], float(parts[2])
        gold.append(s)
        items.append(round(float(space.unit[space.index[a]] @ space.unit[space.index[b]]), 5)
                     if space.has(a) and space.has(b) else None)
        va, vb = space.any_vector(a), space.any_vector(b)
        items_oov.append(round(float(va @ vb), 5) if va is not None and vb is not None else None)
    covered = [i for i, v in enumerate(items) if v is not None]
    covered_oov = [i for i, v in enumerate(items_oov) if v is not None]
    return {
        "pairs": len(gold), "covered": len(covered),
        "coverage": round(len(covered) / max(1, len(gold)), 4),
        "spearman_rho": spearman([gold[i] for i in covered], [items[i] for i in covered]),
        "spearman_rho_with_oov": spearman([gold[i] for i in covered_oov],
                                          [items_oov[i] for i in covered_oov]),
        "covered_with_oov": len(covered_oov),
        "items": items,
    }


def analogies(space: Space, path: Path, max_questions: int, seed: int,
              batch: int = 256) -> dict:
    questions = [l.split() for l in path.read_text(encoding="utf-8").splitlines()
                 if l.strip() and not l.startswith(":")]
    questions = [q for q in questions if len(q) == 4]
    if len(questions) > max_questions:      # same seeded subset for every model
        rng = np.random.default_rng(seed)
        keep = sorted(rng.choice(len(questions), size=max_questions, replace=False))
        questions = [questions[i] for i in keep]
    result = ["-"] * len(questions)
    top5 = 0
    located = [[space.lookup(w) for w in q] for q in questions]
    answerable = [i for i, ids in enumerate(located) if None not in ids]
    for start in range(0, len(answerable), batch):
        chunk = answerable[start:start + batch]
        ids = np.array([located[i] for i in chunk])
        query = unit(space.unit[ids[:, 1]] - space.unit[ids[:, 0]] + space.unit[ids[:, 2]])
        sims = query @ space.unit.T
        for row, i in enumerate(chunk):      # 3CosAdd: the question words are excluded,
            for w in questions[i][:3]:       # in every spelling the vocabulary has
                sims[row, space.folded[fold(w)]] = -np.inf
        best = np.argpartition(-sims, 5, axis=1)[:, :5]
        order = np.take_along_axis(sims, best, axis=1).argsort(axis=1)[:, ::-1]
        best = np.take_along_axis(best, order, axis=1)
        for i, got in zip(chunk, best):
            want = fold(questions[i][3])
            hits = [fold(space.words[j]) == want for j in got]
            result[i] = "1" if hits[0] else "0"
            top5 += any(hits)
    done = [r for r in result if r != "-"]
    return {
        "questions": len(questions), "covered": len(done),
        "coverage": round(len(done) / max(1, len(questions)), 4),
        "accuracy": round(done.count("1") / len(done), 4) if done else None,
        "accuracy_top5": round(top5 / len(done), 4) if done else None,
        "lookup": "folded",
        "items": "".join(result),
    }


def synonyms(space: Space, path: Path) -> dict:
    """Do synonym pairs score above mismatched pairs?

    ``items[i]`` is the share of the other pairs' second words that are less
    similar to the first word of pair ``i`` than its own synonym is; its mean
    is the AUC of telling a synonym from a non-synonym.  ``mean_cosine`` is
    the quantity Allahim & Cherif report.
    """
    pairs = [l.split("\t")[:2] for l in path.read_text(encoding="utf-8").splitlines()
             if len(l.split("\t")) >= 2]
    located = [(space.lookup(a), space.lookup(b)) for a, b in pairs]
    covered = [i for i, (a, b) in enumerate(located) if a is not None and b is not None]
    items = [None] * len(pairs)
    cosines = []
    if len(covered) >= 10:
        left = space.unit[[located[i][0] for i in covered]]
        right = space.unit[[located[i][1] for i in covered]]
        sims = left @ right.T
        own = np.diag(sims)
        for row, i in enumerate(covered):
            others = np.delete(sims[row], row)
            items[i] = round(float((others < own[row]).mean()), 5)
        cosines = own.tolist()
    return {"pairs": len(pairs), "covered": len(covered),
            "coverage": round(len(covered) / max(1, len(pairs)), 4),
            "auc": round(float(np.mean([items[i] for i in covered])), 4) if cosines else None,
            "mean_cosine": round(float(np.mean(cosines)), 4) if cosines else None,
            "lookup": "folded", "items": items}


def classification(space: Space, folder: Path, seed: int, folds: int = 5) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.model_selection import StratifiedKFold
    x, y, seen, known = [], [], 0, 0
    for label_dir in sorted(p for p in folder.iterdir() if p.is_dir()):
        for doc in sorted(label_dir.glob("*.txt")):
            tokens = doc.read_text(encoding="utf-8", errors="replace").split()
            ids = [space.index[t] for t in tokens if t in space.index]
            seen += len(tokens)
            known += len(ids)
            if ids:
                x.append(space.unit[ids].mean(axis=0))
                y.append(label_dir.name)
    if len(set(y)) < 2:
        return {"error": "need at least two classes", "documents": len(y)}
    x, y = np.asarray(x, dtype=np.float32), np.asarray(y)
    scores = []
    for train, test in StratifiedKFold(folds, shuffle=True, random_state=seed).split(x, y):
        clf = LogisticRegression(max_iter=2000, random_state=seed).fit(x[train], y[train])
        scores.append(f1_score(y[test], clf.predict(x[test]), average="macro"))
    return {"documents": len(y), "classes": sorted(set(y.tolist())), "folds": folds,
            "token_coverage": round(known / max(1, seen), 4),
            "macro_f1_mean": round(float(np.mean(scores)), 4),
            "macro_f1_std": round(float(np.std(scores, ddof=1)), 4),
            "macro_f1_folds": [round(float(s), 4) for s in scores]}


def variants(space: Space, probes: dict, k: int = 10) -> dict:
    """Share of a probe's top-k neighbours that are the probe itself, re-spelt.

    ``clitic`` is the definition used throughout the paper.  ``orthographic``
    additionally removes diacritics before comparing, so a diacritised copy of
    the probe counts too -- the relevant quantity for the diacritised arm.
    """
    out = {}
    all_c, all_o = [], []
    for band, words in probes["bands"].items():
        present = [w for w in words if space.has(w)]
        rates_c, rates_o = [], []
        for start in range(0, len(present), 256):
            chunk = present[start:start + 256]
            ids = np.array([space.index[w] for w in chunk])
            sims = space.unit[ids] @ space.unit.T
            sims[np.arange(len(chunk)), ids] = -np.inf
            top = np.argpartition(-sims, k, axis=1)[:, :k]
            for w, row in zip(chunk, top):
                neigh = [space.words[j] for j in row]
                rates_c.append(sum(is_variant(n, w) for n in neigh) / k)
                rates_o.append(sum(is_variant(DIACRITICS.sub("", n), w) for n in neigh) / k)
        out[band] = {"probes": len(words), "evaluated": len(present),
                     "clitic": round(float(np.mean(rates_c)), 4) if rates_c else None,
                     "orthographic": round(float(np.mean(rates_o)), 4) if rates_o else None}
        all_c += rates_c
        all_o += rates_o
    out["all"] = {"evaluated": len(all_c),
                  "clitic": round(float(np.mean(all_c)), 4) if all_c else None,
                  "clitic_sem": round(float(np.std(all_c, ddof=1) / np.sqrt(len(all_c))), 4)
                  if len(all_c) > 1 else None,
                  "orthographic": round(float(np.mean(all_o)), 4) if all_o else None}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", type=Path, default=Path("models"))
    ap.add_argument("--eval", type=Path, default=Path("eval"))
    ap.add_argument("--out", type=Path, default=Path("reports/eval"))
    ap.add_argument("--extra", type=Path, nargs="*", default=[],
                    help="additional .kv files (chain versions, retrained reference)")
    ap.add_argument("--max-questions", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    paths = sorted(p for p in args.models.glob("*.model.kv") if GRID.match(p.name))
    paths += [p for p in args.extra if p.exists()]
    sims = sorted(args.eval.glob("similarity_*.tsv"))
    anas = sorted(args.eval.glob("analogy_*.txt"))
    syns = sorted(args.eval.glob("synonyms_*.tsv"))
    clss = sorted(p for p in args.eval.glob("classification_*") if p.is_dir())
    probe_file = args.eval / "probes.json"
    probes = json.loads(probe_file.read_text(encoding="utf-8")) if probe_file.exists() else None
    print(f"{len(paths)} models | similarity: {[p.name for p in sims]} | "
          f"analogy: {[p.name for p in anas]} | synonyms: {[p.name for p in syns]} | classification: {[p.name for p in clss]} | "
          f"probes: {'yes' if probes else 'NO'}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)

    for path in paths:
        target = args.out / (path.name[: -len(".model.kv")] + ".json")
        if target.exists() and not args.force:
            print(f"skip {path.name} (done)")
            continue
        started = time.time()
        space = Space(path)
        report = {"model": str(path), "vocabulary_size": len(space.words),
                  "subword": space.subword, "similarity": {}, "analogy": {}, "synonyms": {},
                  "classification": {}}
        m = GRID.match(path.name)
        if m:
            report.update(m.groupdict())
        for f in sims:
            report["similarity"][f.stem] = similarity(space, f)
        for f in anas:
            report["analogy"][f.stem] = analogies(space, f, args.max_questions, args.seed)
        for f in syns:
            report["synonyms"][f.stem] = synonyms(space, f)
        for d in clss:
            report["classification"][d.name] = classification(space, d, args.seed)
        if probes:
            report["variants"] = variants(space, probes)
        target.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
        brief = {k: v.get("spearman_rho") for k, v in report["similarity"].items()}
        brief.update({k: v.get("accuracy") for k, v in report["analogy"].items()})
        brief.update({k: v.get("auc") for k, v in report["synonyms"].items()})
        brief.update({k: v.get("macro_f1_mean") for k, v in report["classification"].items()})
        if probes:
            brief["variant@10"] = report["variants"]["all"]["clitic"]
        print(f"{path.name}: {brief} [{time.time() - started:.0f}s]", flush=True)
        del space


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Per-item evaluation of the grid models on item sets that every model shares.

``eval_all.py`` stores a score per model.  The reviewers ask for comparisons
on *identical* items and for uncertainty over items, so this pass keeps the
item-level results:

* **Synonym test.**  The pairs every model covers are found first (vocabulary
  only).  For each model, each of those pairs is scored against the second
  words of the *same* shared pairs, so both the queries and the distractors
  are identical across models.
* **Clitic variants.**  The rate of every probe, not only band means, plus --
  for a model trained on diacritized text -- the same measurement on the most
  frequent diacritized spelling of each probe.
* **Classification.**  Out-of-fold predictions per document, once with each
  model's own vocabulary and once restricted to the vocabulary all models
  share (which removes coverage as a difference between models).

One JSON per model; ``rev_collect.py`` turns them into weighted estimates,
paired intervals and interaction tables.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_all import DIACRITICS, GRID, Space, fold              # noqa: E402
from arabemb.evaluate import is_variant                         # noqa: E402
from arabemb.extrinsic import classify, load_documents          # noqa: E402


def vocabulary(path: Path) -> list[str]:
    from gensim.models import KeyedVectors
    return list(KeyedVectors.load(str(path), mmap="r").index_to_key)


def read_pairs(path: Path) -> list[tuple[str, str]]:
    return [tuple(l.split("\t")[:2]) for l in path.read_text(encoding="utf-8").splitlines()
            if len(l.split("\t")) >= 2]


def synonym_items(space: Space, pairs, shared: list[int]) -> dict:
    located = [(space.lookup(a), space.lookup(b)) for a, b in pairs]
    own = [i for i, (a, b) in enumerate(located) if a is not None and b is not None]
    left = space.unit[[located[i][0] for i in shared]]
    right = space.unit[[located[i][1] for i in shared]]
    sims = left @ right.T
    diag = np.diag(sims)
    auc, ties = [], 0
    for row in range(len(shared)):
        others = np.delete(sims[row], row)
        ties += int((others == diag[row]).sum())
        auc.append(float((others < diag[row]).mean() + 0.5 * (others == diag[row]).mean()))
    # a pair whose two words resolve to one vocabulary type scores 1 trivially
    same_type = sum(1 for i in shared if located[i][0] == located[i][1])
    return {"pairs": len(pairs), "covered_by_this_model": len(own),
            "shared_pairs": len(shared), "auc_shared": round(float(np.mean(auc)), 4),
            "auc_items": [round(v, 5) for v in auc],
            "cosine_items": [round(float(v), 5) for v in diag],
            "ties": ties, "pairs_resolving_to_one_type": same_type,
            "resolved": [[space.words[located[i][0]], space.words[located[i][1]]]
                         for i in shared]}


def neighbours(space: Space, ids: np.ndarray, k: int) -> np.ndarray:
    out = np.empty((len(ids), k), dtype=np.int64)
    for start in range(0, len(ids), 256):
        chunk = ids[start:start + 256]
        sims = space.unit[chunk] @ space.unit.T
        sims[np.arange(len(chunk)), chunk] = -np.inf
        top = np.argpartition(-sims, k, axis=1)[:, :k]
        out[start:start + len(chunk)] = top
    return out


def probe_items(space: Space, probes: dict, diacritized_arm: bool, k: int = 10) -> dict:
    rows = []
    spelled: dict[str, int] = {}
    if diacritized_arm:      # bare form -> most frequent spelling carrying a diacritic
        for i, w in enumerate(space.words):
            bare = DIACRITICS.sub("", w)
            if bare != w and bare not in spelled:
                spelled[bare] = i
    for band, words in probes["bands"].items():
        present = [w for w in words if space.has(w)]
        top = neighbours(space, np.array([space.index[w] for w in present], dtype=np.int64), k) \
            if present else []
        rate = {}
        for w, row in zip(present, top):
            neigh = [space.words[j] for j in row]
            bare = [DIACRITICS.sub("", n) for n in neigh]
            rate[w] = {
                "clitic": sum(is_variant(n, w) for n in neigh) / k,
                "orthographic": sum(is_variant(b, w) for b in bare) / k,
                "same_word_other_diacritics": sum(b == w for b in bare) / k}
        marked = [w for w in words if w in spelled]
        top_m = neighbours(space, np.array([spelled[w] for w in marked], dtype=np.int64), k) \
            if marked else []
        rate_m = {}
        for w, row in zip(marked, top_m):
            bare = [DIACRITICS.sub("", space.words[j]) for j in row]
            rate_m[w] = {
                "spelling": space.words[spelled[w]],
                "orthographic": sum(is_variant(b, w) for b in bare) / k,
                "same_word_other_diacritics": sum(b == w for b in bare) / k,
                "clitic_variant_of_another_form": sum(
                    b != w and is_variant(b, w) for b in bare) / k}
        for w in words:
            rows.append({"band": band, "probe": w, **(rate.get(w) or {}),
                         "diacritized_spelling": rate_m.get(w)})
    return {"k": k, "probes": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", type=Path, default=Path("models"))
    ap.add_argument("--eval", type=Path, default=Path("eval"))
    ap.add_argument("--out", type=Path, default=Path("reports/revision/grid_pass"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    paths = sorted(p for p in args.models.glob("*.model.kv") if GRID.match(p.name))
    if not paths:
        sys.exit(f"no grid models in {args.models}")
    syn_files = sorted(args.eval.glob("synonyms_*.tsv"))
    cls_dirs = sorted(p for p in args.eval.glob("classification_*") if p.is_dir())
    probe_file = args.eval / "probes.json"
    probes = json.loads(probe_file.read_text(encoding="utf-8")) if probe_file.exists() else None

    # ---- pass 1: vocabularies only -> what every model shares -------------
    shared_file = args.out / "_shared.json"
    if shared_file.exists() and not args.force:
        shared = json.loads(shared_file.read_text(encoding="utf-8"))
    else:
        common, covered = None, {f.stem: None for f in syn_files}
        pairs = {f.stem: read_pairs(f) for f in syn_files}
        for path in paths:
            words = vocabulary(path)
            common = set(words) if common is None else common & set(words)
            folded = {fold(w) for w in words}
            for stem, items in pairs.items():
                mine = {i for i, (a, b) in enumerate(items)
                        if fold(a) in folded and fold(b) in folded}
                covered[stem] = mine if covered[stem] is None else covered[stem] & mine
            print(f"vocabulary {path.name}: {len(words):,} | shared so far {len(common):,}",
                  flush=True)
        shared = {"models": [p.name for p in paths], "vocabulary": sorted(common),
                  "synonym_pairs": {k: sorted(v) for k, v in covered.items()}}
        shared_file.write_text(json.dumps(shared, ensure_ascii=False), encoding="utf-8")
    if shared["models"] != [p.name for p in paths]:
        sys.exit("the model set changed since _shared.json was written; rerun with --force")
    allowed = set(shared["vocabulary"])
    documents = {d.name: load_documents(d) for d in cls_dirs}

    # ---- pass 2: one load per model ---------------------------------------
    for path in paths:
        target = args.out / (path.name[: -len(".model.kv")] + ".json")
        if target.exists() and not args.force:
            print(f"skip {path.name} (done)")
            continue
        started = time.time()
        space = Space(path)
        meta = GRID.match(path.name).groupdict()
        report = {"model": str(path), **meta, "vocabulary_size": len(space.words),
                  "shared_vocabulary": len(allowed), "synonyms": {}, "classification": {}}
        for f in syn_files:
            if len(shared["synonym_pairs"][f.stem]) >= 10:
                report["synonyms"][f.stem] = synonym_items(
                    space, read_pairs(f), shared["synonym_pairs"][f.stem])
        if probes:
            report["variants"] = probe_items(space, probes, meta["arm"] == "shakl")
        for name, (docs, labels, digest) in documents.items():
            report["classification"][name] = {
                "sample_sha256": digest,
                "own_vocabulary": classify(space.kv, docs, labels, seed=args.seed),
                "shared_vocabulary": classify(space.kv, docs, labels, seed=args.seed,
                                              allowed=allowed)}
        target.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
        brief = {k: v["auc_shared"] for k, v in report["synonyms"].items()}
        brief.update({k: (v["own_vocabulary"]["macro_f1_mean"],
                          v["shared_vocabulary"]["macro_f1_mean"])
                      for k, v in report["classification"].items()})
        print(f"{path.name}: {brief} [{time.time() - started:.0f}s]", flush=True)
        del space


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Evaluation harness: intrinsic, lexicon-based and extrinsic.

The original code reported "accuracy" of next-word prediction *on the training
set*, which measures memorisation rather than representation quality.  The
metrics here are the ones the embedding literature actually uses, plus a
lexicon-derived probe that exploits the dictionaries already in the corpus.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

log = logging.getLogger("arabemb.evaluate")


# --------------------------------------------------------------------------- #
# 1. Intrinsic: human similarity judgements
# --------------------------------------------------------------------------- #
def word_similarity(kv, pairs_file: Path) -> dict:
    """Spearman rho against a TSV of ``word1 <TAB> word2 <TAB> gold_score``."""
    from scipy.stats import spearmanr

    gold: list[float] = []
    pred: list[float] = []
    seen = oov = 0
    for line in Path(pairs_file).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        w1, w2, score = line.split("\t")[:3]
        seen += 1
        if w1 not in kv or w2 not in kv:
            oov += 1
            continue
        gold.append(float(score))
        pred.append(float(kv.similarity(w1, w2)))
    if len(gold) < 3:
        return {"pairs": seen, "evaluated": len(gold), "oov_rate": 1.0,
                "spearman_rho": None}
    rho, p = spearmanr(gold, pred)
    return {
        "pairs": seen,
        "evaluated": len(gold),
        "oov_rate": round(oov / seen, 4) if seen else 0.0,
        "spearman_rho": round(float(rho), 4),
        "p_value": float(p),
    }


# --------------------------------------------------------------------------- #
# 2. Intrinsic: analogies
# --------------------------------------------------------------------------- #
def analogy(kv, analogy_file: Path, topn: int = 1, restrict: int = 200_000) -> dict:
    """Accuracy on ``a b c d`` lines using the 3CosAdd formulation."""
    correct = total = oov = 0
    per_section: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    section = "default"
    for line in Path(analogy_file).read_text(encoding="utf-8").splitlines():
        if line.startswith(":"):
            section = line[1:].strip() or "default"
            continue
        parts = line.split()
        if len(parts) != 4:
            continue
        a, b, c, d = parts
        total += 1
        if any(w not in kv for w in (a, b, c, d)):
            oov += 1
            continue
        got = kv.most_similar(positive=[b, c], negative=[a], topn=topn,
                              restrict_vocab=restrict)
        hit = int(any(w == d for w, _ in got))
        correct += hit
        per_section[section][0] += hit
        per_section[section][1] += 1
    return {
        "questions": total,
        "oov_rate": round(oov / total, 4) if total else 0.0,
        f"accuracy@{topn}": round(correct / total, 4) if total else 0.0,
        "per_section": {
            k: round(v[0] / v[1], 4) for k, v in per_section.items() if v[1]
        },
    }


# --------------------------------------------------------------------------- #
# 3. Lexicon probe: does the model recover dictionary structure?
# --------------------------------------------------------------------------- #
def build_lexicon_probe(
    lexicon_file: Path,
    out_file: Path,
    max_entries: int = 5000,
    seed: int = 42,
) -> int:
    """Turn a dictionary into a retrieval probe.

    Each line of ``lexicon_file`` is expected to be ``headword <TAB> gloss``
    (or ``headword: gloss`` before normalisation).  For every headword we keep
    the content words of its gloss as positives.  The task is then: given the
    headword, do its gloss terms rank above random vocabulary items?  Because
    the probe is derived from the *lexicon* it must only ever be applied to
    models whose training corpus excludes that lexicon - otherwise it is a
    training-set metric.  ``build_corpus`` records which sources went in, so
    this constraint is checkable.
    """
    rng = random.Random(seed)
    rows: list[tuple[str, list[str]]] = []
    for line in Path(lexicon_file).read_text(encoding="utf-8").splitlines():
        if "\t" in line:
            head, gloss = line.split("\t", 1)
        else:
            parts = line.split(None, 1)
            if len(parts) != 2:
                continue
            head, gloss = parts
        head = head.strip()
        positives = [t for t in gloss.split() if len(t) > 2][:12]
        if head and len(positives) >= 3:
            rows.append((head, positives))
    rng.shuffle(rows)
    rows = rows[:max_entries]
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as handle:
        for head, positives in rows:
            handle.write(f"{head}\t{' '.join(positives)}\n")
    return len(rows)


def lexicon_retrieval(kv, probe_file: Path, k: int = 20,
                      drop_variants: bool = False) -> dict:
    """Mean average precision and recall@k of gloss terms for each headword."""
    aps: list[float] = []
    recalls: list[float] = []
    evaluated = skipped = 0
    for line in Path(probe_file).read_text(encoding="utf-8").splitlines():
        head, _, gloss = line.partition("\t")
        positives = {w for w in gloss.split() if w in kv}
        if head not in kv or len(positives) < 2:
            skipped += 1
            continue
        pool = kv.most_similar(head, topn=k * 6 if drop_variants else k)
        ranked = [w for w, _ in pool
                  if not (drop_variants and is_variant(w, head))][:k]
        hits = 0
        precisions: list[float] = []
        for rank, word in enumerate(ranked, start=1):
            if word in positives:
                hits += 1
                precisions.append(hits / rank)
        aps.append(sum(precisions) / min(len(positives), k) if precisions else 0.0)
        recalls.append(hits / len(positives))
        evaluated += 1
    if not evaluated:
        return {"evaluated": 0, "skipped": skipped}
    return {
        "evaluated": evaluated,
        "skipped": skipped,
        "MAP": round(float(np.mean(aps)), 4),
        f"recall@{k}": round(float(np.mean(recalls)), 4),
    }


# --------------------------------------------------------------------------- #
# 4. Extrinsic: topic classification with averaged embeddings
# --------------------------------------------------------------------------- #
def classification(
    kv, dataset_dir: Path, seed: int = 42, max_per_class: int = 2000
) -> dict:
    """Logistic regression over mean-pooled vectors.

    ``dataset_dir`` holds one sub-directory per label, each containing UTF-8
    text files.  Mean pooling is deliberately simple: the point is to compare
    *embeddings*, so the classifier must not be able to compensate for them.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import train_test_split

    vectors: list[np.ndarray] = []
    labels: list[str] = []
    dim = kv.vector_size
    for label_dir in sorted(p for p in Path(dataset_dir).iterdir() if p.is_dir()):
        files = sorted(label_dir.glob("*.txt"))[:max_per_class]
        for path in files:
            tokens = path.read_text(encoding="utf-8", errors="replace").split()
            present = [kv[t] for t in tokens if t in kv]
            if not present:
                continue
            vectors.append(np.mean(present, axis=0))
            labels.append(label_dir.name)
    if len(set(labels)) < 2:
        return {"documents": len(vectors), "error": "need at least two classes"}

    x = np.asarray(vectors, dtype=np.float32).reshape(-1, dim)
    x_tr, x_te, y_tr, y_te = train_test_split(
        x, labels, test_size=0.2, random_state=seed, stratify=labels
    )
    clf = LogisticRegression(max_iter=2000, random_state=seed).fit(x_tr, y_tr)
    pred = clf.predict(x_te)
    return {
        "documents": len(labels),
        "classes": sorted(set(labels)),
        "accuracy": round(float(accuracy_score(y_te, pred)), 4),
        "macro_f1": round(float(f1_score(y_te, pred, average="macro")), 4),
    }


# --------------------------------------------------------------------------- #
# 4b. Clitic variants: how much of a neighbour list is the probe itself?
# --------------------------------------------------------------------------- #
# Arabic writes conjunctions, prepositions and the definite article as attached
# prefixes, and object/possessive pronouns as attached suffixes. A word-level
# model therefore learns separate vectors for والعلم / للعلم / بالعلم / فالعلم,
# all of which sit close to العلم. They crowd out the semantic neighbours and,
# more damagingly, crowd out the gold terms in any retrieval-style evaluation.
#
# The inventory below is deliberately conservative -- only unambiguous clitics
# and the definite article, never inflectional affixes -- so the rate it
# reports is a LOWER BOUND on the true variant rate.

PROCLITICS = (
    "وبال", "فبال", "وكال", "فكال", "وال", "فال", "بال", "كال",
    "لل", "ال", "و", "ف", "ب", "ك", "ل",
)
ENCLITICS = (
    "هما", "كما", "هن", "هم", "كن", "كم", "نا", "ني", "ها", "ه", "ك", "ي",
)
MIN_STEM = 3


def reduce_clitics(word: str) -> str:
    """Strip at most one proclitic run and one enclitic, guarding stem length."""
    for prefix in PROCLITICS:
        if word.startswith(prefix) and len(word) - len(prefix) >= MIN_STEM:
            word = word[len(prefix):]
            break
    for suffix in ENCLITICS:
        if word.endswith(suffix) and len(word) - len(suffix) >= MIN_STEM:
            word = word[: -len(suffix)]
            break
    return word


def is_variant(candidate: str, probe: str) -> bool:
    """True when two surface forms plausibly share one lexeme."""
    if candidate == probe:
        return True
    a, b = reduce_clitics(candidate), reduce_clitics(probe)
    if a == b:
        return True
    # One reduced form extends the other by a single inflectional character,
    # e.g. شعر / شعرا. The rule is kept this tight on purpose: allowing two
    # characters would swallow genuine derivational neighbours -- العلماء
    # ("scholars") reduces to علماء, two characters longer than علم -- and
    # those are exactly the semantic relatives the evaluation wants to keep.
    short, long_ = sorted((a, b), key=len)
    return (len(short) >= MIN_STEM
            and len(long_) - len(short) == 1
            and long_.startswith(short)
            and long_[-1] in "اةينو")


def variant_rate(kv, probes: list[str], k: int = 10) -> dict:
    """Share of each probe's top-k neighbours that are its own clitic variants."""
    per_probe, rates = {}, []
    for probe in probes:
        if probe not in kv:
            continue
        neighbours = [w for w, _ in kv.most_similar(probe, topn=k)]
        variants = [w for w in neighbours if is_variant(w, probe)]
        per_probe[probe] = {
            "variants": variants,
            "rate": round(len(variants) / len(neighbours), 4) if neighbours else 0.0,
        }
        rates.append(len(variants) / max(1, len(neighbours)))
    return {
        "probes_evaluated": len(per_probe),
        f"mean_variant_rate@{k}": round(float(np.mean(rates)), 4) if rates else None,
        "per_probe": per_probe,
        "note": ("conservative lower bound: only unambiguous clitics and the "
                 "definite article are stripped, never inflectional affixes"),
    }


def vocabulary_variant_share(kv, sample: int = 200_000) -> dict:
    """How much of the vocabulary is clitic variants of a form already present."""
    keys = kv.index_to_key[:sample]
    present = set(keys)
    collapsed = sum(1 for w in keys
                    if (r := reduce_clitics(w)) != w and r in present)
    return {
        "types_examined": len(keys),
        "types_reducible_to_another_type": collapsed,
        "share": round(collapsed / len(keys), 4) if keys else 0.0,
    }


# --------------------------------------------------------------------------- #
# 5. Coverage and qualitative dump
# --------------------------------------------------------------------------- #
def coverage(kv, wordlist: Path) -> dict:
    words = [w for w in Path(wordlist).read_text(encoding="utf-8").split() if w]
    known = sum(1 for w in words if w in kv)
    return {"queried": len(words), "in_vocabulary": known,
            "coverage": round(known / len(words), 4) if words else 0.0}


def nearest_neighbours(kv, targets: list[str], k: int = 10,
                       drop_variants: bool = False) -> dict:
    """Top-k neighbours, optionally with the probe's own clitic variants removed.

    Dropping them is the difference between inspecting the morphology and
    inspecting the semantics; both views are useful, so neither is the default
    for the other's purpose.
    """
    out: dict[str, list] = {}
    for target in targets:
        if target not in kv:
            out[target] = []
            continue
        pool = kv.most_similar(target, topn=k * 6 if drop_variants else k)
        rows = [[w, round(float(sc), 4)] for w, sc in pool
                if not (drop_variants and is_variant(w, target))]
        out[target] = rows[:k]
    return out


# --------------------------------------------------------------------------- #
def load_kv(path: Path):
    from gensim.models import KeyedVectors
    if str(path).endswith(".kv"):
        return KeyedVectors.load(str(path))
    from gensim.models import FastText, Word2Vec
    try:
        return Word2Vec.load(str(path)).wv
    except Exception:
        return FastText.load(str(path)).wv


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--similarity", type=Path, default=None)
    parser.add_argument("--analogy", type=Path, default=None)
    parser.add_argument("--lexicon-probe", type=Path, default=None)
    parser.add_argument("--classification-dir", type=Path, default=None)
    parser.add_argument("--coverage-list", type=Path, default=None)
    parser.add_argument("--neighbours", nargs="*", default=[])
    parser.add_argument("--drop-variants", action="store_true",
                        help="exclude the probe's own clitic variants "
                             "(والعلم, للعلم, ...) from neighbour lists and "
                             "from the lexicon probe")
    parser.add_argument("--variant-report", nargs="*", default=None,
                        metavar="WORD",
                        help="measure what share of each probe's neighbours "
                             "are its own clitic variants")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    logging.basicConfig(
        format="%(asctime)s %(levelname)s %(name)s: %(message)s", level=logging.INFO
    )
    kv = load_kv(args.model)
    report: dict = {"model": str(args.model), "vocabulary_size": len(kv),
                    "vector_size": kv.vector_size}
    if args.similarity:
        report["word_similarity"] = word_similarity(kv, args.similarity)
    if args.analogy:
        report["analogy"] = analogy(kv, args.analogy)
    if args.lexicon_probe:
        report["lexicon_retrieval"] = lexicon_retrieval(
            kv, args.lexicon_probe, drop_variants=args.drop_variants)
    if args.classification_dir:
        report["classification"] = classification(kv, args.classification_dir)
    if args.coverage_list:
        report["coverage"] = coverage(kv, args.coverage_list)
    if args.neighbours:
        report["nearest_neighbours"] = nearest_neighbours(
            kv, args.neighbours, drop_variants=args.drop_variants)
    if args.variant_report is not None:
        probes = args.variant_report or args.neighbours
        report["clitic_variants"] = variant_rate(kv, probes)
        report["vocabulary_variants"] = vocabulary_variant_share(kv)

    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()

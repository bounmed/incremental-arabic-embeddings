# -*- coding: utf-8 -*-
"""Versioned incremental updating of an embedding model, with drift measurement.

Fixes relative to ``gensim_cbow_update.py``:
  * provenance is read from a sidecar manifest instead of a monkey-patched
    ``model.metadata`` attribute (which crashed with ``AttributeError`` on any
    model not produced by that same script, and with ``TypeError`` whenever the
    version was absent);
  * ``start_alpha`` / ``end_alpha`` are set explicitly and default to a small
    value - gensim otherwise restarts the schedule at the original ``alpha``,
    so an increment takes full-size steps and can overwrite the vectors learned
    from the base corpus;
  * versions are written as ``<stem>.v<N><suffix>`` instead of appending to the
    previous filename, so repeated updates do not produce ``m.bin.1.2.3``;
  * every update emits a drift report (Procrustes-aligned cosine displacement
    and k-NN Jaccard overlap) so the stability cost of the update is measured
    rather than assumed;
  * ``--threshold cumulative`` applies ``min_count`` to the frequency a word has
    accumulated over *every* corpus the model has seen, instead of to the
    increment alone (gensim's behaviour, kept as ``--threshold increment``).
    Per-increment thresholding silently loses every word that is rare in each
    slice but frequent overall; ``--replay`` additionally re-reads the earlier
    sentences of the words admitted by this update, so their vectors are
    trained on all their occurrences.
"""

from __future__ import annotations

import argparse
import copy
import logging
import re
import time
from pathlib import Path

from . import pending as pending_state
from .corpus import LineSentenceCorpus, sha256_of, write_manifest
from .train import load_manifest, manifest_path

THRESHOLDS = ("increment", "cumulative")
# "targeted": the earlier sentences of the words admitted by this update.
# "random":   the same number of earlier tokens, drawn at random -- a control
#             that matches the extra exposure without targeting the new words.
#             ``replay_mode="random", replay_seed=s`` and ``replay_random_seed=s``
#             are two spellings of the same thing.
REPLAY_MODES = ("targeted", "random")

log = logging.getLogger("arabemb.incremental")


RE_VERSION_SUFFIX = re.compile(r"\.v\d+$")


def version_root(base: Path) -> Path:
    """Strip a trailing ``.vN`` so version tags never compound.

    Naming each version off the *previous file* produced
    ``model.v2.v3.v4.model``; the driver script, which composes names from the
    original model, then looked for ``model.v3.model`` and failed. Versions are
    now always named from the unversioned root.
    """
    stem = base.stem
    while RE_VERSION_SUFFIX.search(stem):
        stem = RE_VERSION_SUFFIX.sub("", stem)
    return base.with_name(stem + base.suffix)


def versioned_path(base: Path, version: int) -> Path:
    root = version_root(base)
    return root.with_name(f"{root.stem}.v{version}{root.suffix}")


def resolve_history(manifest: dict, explicit: list[Path] | None) -> list[Path]:
    """Every corpus the parent model has been trained on, oldest first."""
    if explicit:
        return [Path(p) for p in explicit]
    if manifest.get("history"):
        return [Path(p) for p in manifest["history"]]
    seen: list[Path] = []
    base = (manifest.get("corpus") or {}).get("path")
    if base:
        seen.append(Path(base))
    earlier = (manifest.get("update") or {}).get("corpus")
    if earlier and int(manifest.get("version", 1)) == 2:
        seen.append(Path(earlier))       # a v2 written before "history" existed
    elif earlier:
        return []                        # deeper chain without history: ask
    return seen


def update(
    model_path: Path,
    new_corpus: Path,
    out_path: Path | None = None,
    epochs: int = 3,
    start_alpha: float = 0.005,
    end_alpha: float = 1e-4,
    freeze_vocabulary: bool = False,
    limit_sentences: int | None = None,
    measure_drift: bool = True,
    threshold: str = "increment",
    history: list[Path] | None = None,
    replay: bool = False,
    replay_random_seed: int | None = None,
    replay_mode: str = "targeted",
    replay_seed: int = 0,
) -> dict:
    from gensim.models import FastText, Word2Vec

    if threshold not in THRESHOLDS:
        raise ValueError(f"threshold must be one of {THRESHOLDS}, got {threshold!r}")
    if replay_mode not in REPLAY_MODES:
        raise ValueError(f"replay_mode must be one of {REPLAY_MODES}, got {replay_mode!r}")
    if replay_mode == "random" and replay_random_seed is None:
        replay_random_seed = replay_seed
    if replay and threshold != "cumulative":
        raise ValueError("--replay only applies to --threshold cumulative")
    if threshold == "cumulative" and freeze_vocabulary:
        raise ValueError("--freeze-vocabulary admits no words; "
                         "it cannot be combined with --threshold cumulative")

    parent_manifest = load_manifest(model_path)
    parent_version = int(parent_manifest.get("version", 0))
    seen = resolve_history(parent_manifest, history)

    loader = FastText if "fasttext" in str(
        parent_manifest.get("train_config", {}).get("architecture", "")
    ) else Word2Vec
    model = loader.load(str(model_path))

    before = copy.deepcopy(model.wv) if measure_drift else None
    size_before = len(model.wv)
    corpus = LineSentenceCorpus(new_corpus, limit=limit_sentences)
    bookkeeping = {"threshold": threshold, "replay": bool(replay)}

    overhead_started = time.time()
    timing: dict[str, float] = {}
    tick = time.time()
    train_corpus = corpus
    total_examples = total_words = None
    carried = None
    if threshold == "cumulative":
        min_count = int(model.min_count)
        state = pending_state.load(model_path)
        if state is not None:
            carried = state["counts"]
            bookkeeping["pending_source"] = "sidecar"
        else:
            missing = [str(p) for p in seen if not Path(p).exists()]
            if not seen or missing:
                raise FileNotFoundError(
                    "cumulative thresholding needs the counts of the words that "
                    "were below min_count so far. No sidecar "
                    f"({pending_state.pending_path(model_path).name}) exists and "
                    "the earlier corpora cannot be read "
                    f"(missing: {missing or 'none recorded'}). Pass them with "
                    "--history.")
            carried = pending_state.bootstrap(model.wv.key_to_index, seen)
            bookkeeping["pending_source"] = "bootstrapped from history"
        timing["count_table_load_seconds"] = time.time() - tick
        tick = time.time()
        increment_counts, n_sent, n_tok = pending_state.count_tokens(
            new_corpus, limit=limit_sentences)
        timing["vocabulary_scan_seconds"] = time.time() - tick
        tick = time.time()
        previous = carried
        frequencies, graduating, carried = pending_state.split_increment(
            increment_counts, model.wv.key_to_index, previous, min_count)
        admitted_alone = sum(
            1 for w in graduating if increment_counts[w] >= min_count)
        model.build_vocab_from_freq(frequencies, update=True, corpus_count=n_sent)
        total_examples, total_words = n_sent, n_tok
        timing["vocabulary_update_seconds"] = time.time() - tick
        tick = time.time()
        bookkeeping.update({
            "min_count": min_count,
            "admitted": len(graduating),
            "admitted_by_increment_alone": admitted_alone,
            "admitted_only_by_cumulative_count": len(graduating) - admitted_alone,
            "pending_types_after": len(carried),
        })
        if replay:
            missing = [str(p) for p in seen if not Path(p).exists()]
            if missing:
                raise FileNotFoundError(
                    f"--replay needs the earlier corpora; missing: {missing}")
            # every admitted word that was seen before: its earlier contexts
            # were never trained on, whichever rule admitted it now
            recalled = {w for w in graduating if previous.get(w, 0) > 0}
            replay_file = Path(str(out_path or model_path) + ".replay.tmp")
            r_sent, r_tok = pending_state.select_replay(seen, recalled, replay_file)
            timing["replay_retrieval_seconds"] = time.time() - tick
            bookkeeping["replay_words"] = len(recalled)
            bookkeeping["replay_mode"] = (
                "random" if replay_random_seed is not None else "targeted")
            if replay_random_seed is not None:
                # exposure-matched control: the same amount of earlier text,
                # chosen at random instead of by the admitted words
                bookkeeping["replay_targeted_tokens"] = r_tok
                r_sent, r_tok = pending_state.select_random(
                    seen, r_tok, replay_file, seed=replay_random_seed)
                bookkeeping["replay_selection"] = "random"
                bookkeeping["replay_random_seed"] = replay_random_seed
            bookkeeping["replay_bytes"] = replay_file.stat().st_size
            train_corpus = pending_state.ChainCorpus(
                [replay_file, new_corpus], limit_last=limit_sentences)
            total_examples += r_sent
            total_words += r_tok
            bookkeeping.update({"replay_sentences": r_sent, "replay_tokens": r_tok})
    elif not freeze_vocabulary:
        model.build_vocab(corpus, update=True)
        timing["vocabulary_scan_seconds"] = time.time() - tick
    overhead = time.time() - overhead_started

    started = time.time()
    model.train(
        train_corpus,
        total_examples=total_examples if total_examples is not None else model.corpus_count,
        total_words=total_words if total_words is not None else model.corpus_total_words,
        epochs=epochs,
        start_alpha=start_alpha,
        end_alpha=end_alpha,
    )
    elapsed = time.time() - started
    if threshold == "cumulative" and replay:
        replay_file.unlink(missing_ok=True)
    bookkeeping["overhead_seconds"] = round(overhead, 2)
    bookkeeping["timing"] = {k: round(v, 2) for k, v in timing.items()}
    bookkeeping["trained_sentences"] = int(
        total_examples if total_examples is not None else model.corpus_count)
    bookkeeping["trained_tokens_per_epoch"] = int(
        total_words if total_words is not None else model.corpus_total_words)

    version = parent_version + 1
    target = out_path or versioned_path(model_path, version)
    target.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(target))
    model.wv.save(str(target.with_suffix(target.suffix + ".kv")))

    manifest = dict(parent_manifest)
    manifest.update({
        "schema": "arabemb/model-manifest/1",
        "version": version,
        "parent": str(model_path),
        "parent_version": parent_version,
        "model_file": str(target),
        "version_root": str(version_root(model_path)),
        "update": {
            "corpus": str(new_corpus),
            "corpus_sha256": sha256_of(new_corpus),
            "epochs": epochs,
            "start_alpha": start_alpha,
            "end_alpha": end_alpha,
            "freeze_vocabulary": freeze_vocabulary,
            "limit_sentences": limit_sentences,
            "elapsed_seconds": round(elapsed, 2),
            "new_words": len(model.wv) - size_before,
            **bookkeeping,
        },
        "history": [str(p) for p in seen] + [str(new_corpus)],
        "vocabulary": {"size": len(model.wv)},
    })
    if carried is not None:
        tick = time.time()
        sidecar = pending_state.save(target, carried, int(model.min_count),
                                     manifest["history"])
        manifest["update"]["timing"]["count_table_save_seconds"] = round(
            time.time() - tick, 2)
        manifest["update"]["count_table_bytes"] = sidecar.stat().st_size
        manifest["update"]["pending_bytes"] = manifest["update"]["count_table_bytes"]
    if measure_drift and before is not None:
        from .drift import drift_report
        manifest["drift"] = drift_report(before, model.wv)
        log.info("drift: %s", manifest["drift"])

    write_manifest(manifest_path(target), manifest)
    log.info("saved version %d -> %s", version, target)
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True,
                        help="new (already normalised) corpus increment")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--start-alpha", type=float, default=0.005)
    parser.add_argument("--end-alpha", type=float, default=1e-4)
    parser.add_argument("--freeze-vocabulary", action="store_true",
                        help="do not admit new types (isolates the effect of "
                             "re-training on the pre-existing vocabulary)")
    parser.add_argument("--limit-sentences", type=int, default=None)
    parser.add_argument("--no-drift", action="store_true")
    parser.add_argument("--threshold", choices=THRESHOLDS, default="increment",
                        help="'increment' applies min_count to the new corpus "
                             "alone (gensim's behaviour); 'cumulative' applies "
                             "it to the frequency accumulated over every corpus "
                             "seen so far")
    parser.add_argument("--replay", action="store_true",
                        help="with --threshold cumulative: also train on the "
                             "earlier sentences of the words admitted only "
                             "because of their accumulated count")
    parser.add_argument("--replay-mode", choices=REPLAY_MODES, default="targeted",
                        help="'random' replays the same number of earlier "
                             "tokens drawn at random (exposure-matched control)")
    parser.add_argument("--replay-seed", type=int, default=0)
    parser.add_argument("--history", type=Path, nargs="*", default=None,
                        help="corpora the model was already trained on, oldest "
                             "first (default: read from the manifest)")
    args = parser.parse_args(argv)

    logging.basicConfig(
        format="%(asctime)s %(levelname)s %(name)s: %(message)s", level=logging.INFO
    )
    update(
        args.model, args.corpus, out_path=args.out, epochs=args.epochs,
        start_alpha=args.start_alpha, end_alpha=args.end_alpha,
        freeze_vocabulary=args.freeze_vocabulary,
        limit_sentences=args.limit_sentences, measure_drift=not args.no_drift,
        threshold=args.threshold, history=args.history, replay=args.replay,
        replay_mode=args.replay_mode, replay_seed=args.replay_seed,
    )


if __name__ == "__main__":
    main()

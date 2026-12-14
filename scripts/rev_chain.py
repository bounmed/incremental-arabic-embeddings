#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run one incremental chain and write one self-contained JSON report.

One job = one base model, one stream of increments, one update rule, one
schedule.  The updates go through ``arabemb.incremental.update`` -- the code
path the paper reports -- into a scratch folder that is deleted afterwards, so
a matrix of hundreds of chains costs megabytes of disk instead of hundreds of
gigabytes.

Rules
-----
  increment      min_count applied to each increment alone (gensim's default)
  cumulative     min_count applied to the count accumulated since the base
  replay         cumulative + the earlier sentences of the admitted words
  replay_random  cumulative + the same number of earlier tokens drawn at
                 random (exposure-matched control for ``replay``)

What is measured, per update: vocabulary, admission counts, stability against
the previous version and against the base (fixed anchors: the base model's
5,000 most frequent types), seconds split into bookkeeping and training.
At the end of the chain: agreement with the retrained reference(s), the
untrained-vector control for recovered words, and document classification
with stored predictions.

``--timing`` skips every measurement that is not a clock or a memory reading.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arabemb import pending as pending_state                    # noqa: E402
from arabemb.incremental import update                          # noqa: E402
from arabemb.train import load_manifest                         # noqa: E402

RULES = {
    "increment": dict(threshold="increment", replay=False),
    "cumulative": dict(threshold="cumulative", replay=False),
    "replay": dict(threshold="cumulative", replay=True, replay_mode="targeted"),
    "replay_random": dict(threshold="cumulative", replay=True, replay_mode="random"),
}


def peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


def link_model(source: Path, target: Path) -> None:
    """Make ``target`` load as ``source`` without copying the arrays."""
    target.parent.mkdir(parents=True, exist_ok=True)
    for item in source.parent.glob(source.name + "*"):
        suffix = item.name[len(source.name):]
        if suffix.startswith(".pending") or suffix.startswith(".ckpt"):
            continue
        link = target.parent / (target.name + suffix)
        if suffix == ".manifest.json":
            shutil.copyfile(item, link)
        else:
            os.symlink(item.resolve(), link)


def remove_model(path: Path) -> None:
    for item in path.parent.glob(path.name + "*"):
        item.unlink()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True, help="base model (.model)")
    ap.add_argument("--increments", type=Path, nargs="*", default=[],
                    help="none = score the base itself (the 'no update' row)")
    ap.add_argument("--count-increments", type=Path, nargs="*", default=None,
                    help="stream used only to decide which words count as kept "
                         "or recovered (default: --increments)")
    ap.add_argument("--admission-base-kv", type=Path, default=None,
                    help="vocabulary the admission bookkeeping starts from "
                         "(default: the base). Needed to score a retrained "
                         "model, whose own vocabulary is already complete")
    ap.add_argument("--admission-base-corpus", type=Path, default=None)
    ap.add_argument("--rule", choices=sorted(RULES), default="increment")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--start-alpha", type=float, default=0.005)
    ap.add_argument("--end-alpha", type=float, default=1e-4)
    ap.add_argument("--base-corpus", type=Path, default=None,
                    help="corpus the base was trained on (default: its manifest)")
    ap.add_argument("--reference", type=Path, default=None,
                    help=".kv of the model retrained on base + all increments")
    ap.add_argument("--reference-other-seed", type=Path, default=None)
    ap.add_argument("--classification", type=Path, nargs="*", default=[],
                    help="folders of labelled documents (one sub-folder per class)")
    ap.add_argument("--scratch", type=Path, default=Path("models_rev/scratch"))
    ap.add_argument("--keep-final", type=Path, default=None,
                    help="save the final KeyedVectors here (.kv)")
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--replay-seed", type=int, default=0)
    ap.add_argument("--tag", required=True, help="unique job name")
    ap.add_argument("--meta", default="{}", help="JSON copied into the report")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.out.exists() and not args.force:
        print(f"skip {args.tag}: {args.out} exists")
        return
    import logging
    logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        level=logging.WARNING)

    started = time.time()
    rule = RULES[args.rule]
    base_manifest = load_manifest(args.base)
    base_corpus = args.base_corpus or Path(base_manifest["corpus"]["path"])
    work = args.scratch / args.tag
    shutil.rmtree(work, ignore_errors=True)
    current = work / "chain.v1.model"
    link_model(args.base, current)

    report = {
        "schema": "arabemb/chain-report/1", "tag": args.tag, "rule": args.rule,
        "meta": json.loads(args.meta), "base": str(args.base),
        "base_seed": base_manifest.get("train_config", {}).get("seed"),
        "architecture": base_manifest.get("train_config", {}).get("architecture"),
        "base_corpus": str(base_corpus),
        "increments": [str(p) for p in args.increments],
        "schedule": {"epochs": args.epochs, "start_alpha": args.start_alpha,
                     "end_alpha": args.end_alpha},
        "timing_only": bool(args.timing), "updates": [],
    }

    # The count table of sub-threshold words is one-off state a deployment
    # writes when the base is trained; it is built here, timed on its own, and
    # not charged to the first update.
    if rule["threshold"] == "cumulative":
        from gensim.models import KeyedVectors
        t0 = time.time()
        vocab = KeyedVectors.load(str(args.base) + ".kv", mmap="r").key_to_index
        carried = pending_state.bootstrap(vocab, [base_corpus])
        sidecar = pending_state.save(current, carried, int(base_manifest.get(
            "train_config", {}).get("min_count", 10)), [str(base_corpus)])
        report["base_count_table"] = {
            "seconds": round(time.time() - t0, 2), "types": len(carried),
            "bytes": sidecar.stat().st_size}
        del carried, vocab

    base_kv = None
    if not args.timing:
        from arabemb.drift import drift_report
        from arabemb.evaluate import load_kv
        base_kv = load_kv(Path(str(args.base) + ".kv"))

    history = [base_corpus]
    for step, increment in enumerate(args.increments, start=1):
        target = work / f"chain.v{step + 1}.model"
        t0 = time.time()
        manifest = update(
            current, increment, out_path=target, epochs=args.epochs,
            start_alpha=args.start_alpha, end_alpha=args.end_alpha,
            measure_drift=not args.timing, history=list(history),
            replay_seed=args.replay_seed + step, **rule)
        wall = time.time() - t0
        row = {"update": step, "increment": str(increment),
               "vocabulary": manifest["vocabulary"]["size"],
               "wall_seconds": round(wall, 2),
               "train_seconds": manifest["update"]["elapsed_seconds"],
               "bookkeeping_seconds": manifest["update"]["overhead_seconds"],
               "peak_rss_mb": peak_rss_mb(),
               "bookkeeping": {k: v for k, v in manifest["update"].items() if k not in (
                   "corpus", "epochs", "start_alpha", "end_alpha", "elapsed_seconds",
                   "overhead_seconds", "freeze_vocabulary", "limit_sentences")}}
        if not args.timing:
            drift = dict(manifest.get("drift", {}))
            drift.pop("stability_interpretation", None)
            row["stability_vs_previous"] = drift
            new_kv = load_kv(Path(str(target) + ".kv"))
            against_base = drift_report(base_kv, new_kv)
            against_base.pop("stability_interpretation", None)
            row["stability_vs_base"] = against_base
            row["anchors_are_base_top5000"] = (
                [w for w in base_kv.index_to_key if w in new_kv.key_to_index][:5000]
                == list(base_kv.index_to_key[:5000]))
            del new_kv
        report["updates"].append(row)
        print(f"[{args.tag}] update {step}: |V|={row['vocabulary']:,} "
              f"train {row['train_seconds']}s + bookkeeping {row['bookkeeping_seconds']}s",
              flush=True)
        remove_model(current)
        history.append(increment)
        current = target

    final_kv_path = Path(str(current) + ".kv")
    if not args.timing:
        from arabemb.fidelity import fidelity, simulate_rules
        final = load_kv(final_kv_path)
        stream = args.increments if args.count_increments is None else args.count_increments
        counts = [pending_state.count_tokens(p)[0] for p in stream]
        min_count = int(base_manifest.get("train_config", {}).get("min_count", 10))
        start_kv = load_kv(args.admission_base_kv) if args.admission_base_kv else base_kv
        start_corpus = args.admission_base_corpus or base_corpus
        sim = simulate_rules(start_kv.key_to_index,
                             pending_state.bootstrap(start_kv.key_to_index, [start_corpus]),
                             counts, min_count)
        report["admission"] = sim["versions"]
        report["admission_stream"] = [str(p) for p in stream]
        if args.increments and args.count_increments is None:
            expected = (sim["per_increment_vocabulary"] if args.rule == "increment"
                        else sim["cumulative_vocabulary"])
            report["vocabulary_matches_counting"] = set(final.key_to_index) == expected
        # how often each word admitted during the chain was trained on
        admitted_at = (sim["per_increment_admitted_at"] if args.rule == "increment"
                       else sim["cumulative_admitted_at"])
        exposures = {}
        for word, first in (admitted_at.items() if args.increments else ()):
            seen = sum(counts[s - 1].get(word, 0) for s in range(first, len(counts) + 1))
            if args.rule == "replay":
                seen += sim["seen_before_admission"].get(word, 0)
            exposures[word] = seen * args.epochs
        if args.reference:
            ref = load_kv(args.reference)
            trained = bool(args.increments)
            extra = dict(exposures=exposures,
                         seed=report["base_seed"] if trained else None,
                         base_vocabulary=start_kv.key_to_index if trained else None)
            report["fidelity"] = fidelity(ref, final, sim["per_increment_vocabulary"], **extra)
            if args.reference_other_seed:
                other = load_kv(args.reference_other_seed)
                report["fidelity_other_reference"] = fidelity(
                    other, final, sim["per_increment_vocabulary"], **extra)
                del other
            del ref
        from arabemb.extrinsic import classify, load_documents
        report["classification"] = {}
        for folder in args.classification:
            if folder.is_dir():
                docs, labels, digest = load_documents(folder)
                report["classification"][folder.name] = {
                    "sample_sha256": digest, **classify(final, docs, labels)}
        if args.keep_final:
            args.keep_final.parent.mkdir(parents=True, exist_ok=True)
            final.save(str(args.keep_final))
            report["final_kv"] = str(args.keep_final)

    report["peak_rss_mb"] = peak_rss_mb()
    report["total_seconds"] = round(time.time() - started, 2)
    shutil.rmtree(work, ignore_errors=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    tmp.replace(args.out)
    print(f"[{args.tag}] done in {report['total_seconds']:.0f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()

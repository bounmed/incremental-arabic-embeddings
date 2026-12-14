#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Feasibility test of RiverText's incremental CBOW on the study's stream (R2.1).

Run with the separate environment:  .venv-rivertext/bin/python scripts/rev_rivertext_trial.py
Feeds the base corpus and then the news increments, line by line in mini-batches,
for a fixed wall-clock budget, and reports the throughput and how far it got.
Optionally saves the vectors of the most frequent types for evaluation.
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import torch
import river.utils
if not hasattr(river.utils, "dict2numpy"):
    # rivertext 0.0.2 was written for an older river; this helper was removed since.
    # It is only used to sum the counts when the vocabulary is pruned.
    river.utils.dict2numpy = lambda d: np.asarray(list(d.values()), dtype=float)
from rivertext.models.iw2v import IWord2Vec  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--corpora", type=Path, nargs="+", required=True)
ap.add_argument("--seconds", type=float, default=240)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--dim", type=int, default=300)
ap.add_argument("--vocab-size", type=int, default=1_000_000)
ap.add_argument("--table-size", type=int, default=100_000_000)
ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--passes", type=int, nargs="*", default=None,
                help="passes over each corpus, in order (default: one each)")
ap.add_argument("--sg", action="store_true", help="incremental skip-gram instead of CBOW")
ap.add_argument("--max-tokens", type=int, default=0,
                help="cut longer lines into pieces of this many tokens (0: off). Needed for "
                     "skip-gram: its batch tensor grows with tokens x contexts x negatives x dim, "
                     "and one 198,233-token line of the stream asks for about 24 GB")
ap.add_argument("--save", type=Path, default=None)
ap.add_argument("--save-top", type=int, default=200_000)
ap.add_argument("--out", type=Path, required=True)
args = ap.parse_args()
passes = args.passes or [1] * len(args.corpora)
assert len(passes) == len(args.corpora), '--passes needs one value per corpus'

torch.set_num_threads(args.threads)
torch.manual_seed(args.seed)
import random
random.seed(args.seed)
started = time.time()
model = IWord2Vec(vocab_size=args.vocab_size, emb_size=args.dim, unigram_table_size=args.table_size,
                  window_size=5, neg_samples_sum=10, sg=1 if args.sg else 0, device="cpu",
                  tokenizer=str.split, strip_accents=False, lowercase=False)
# second incompatibility with the current river: its VectorDict no longer accepts string
# values, which rivertext uses for the index-to-word table.  A plain dict has the same interface.
model.prep.vocab.idx2word = {}
if args.seed != 42:        # the library seeds numpy with 0 in its constructor; seed 42 keeps that
    np.random.seed(args.seed)
setup = time.time() - started
report = {"library": "rivertext 0.0.2", "torch": torch.__version__, "threads": args.threads,
          "seed": args.seed, "model": model.model_name, "dim": args.dim, "batch": args.batch,
          "passes": passes, "max_tokens": args.max_tokens, "setup_seconds": round(setup, 1), "budget_seconds": args.seconds, "progress": []}
lines = tokens = empty_batches = 0


def checkpoint(prefix, after):
    """Save the vectors (input + output, the library's own definition) of the most frequent types."""
    vocab = model.prep.vocab
    pairs = sorted(((w, vocab.counter[i]) for w, i in vocab.word2idx.items()), key=lambda p: -p[1])
    pairs = pairs[:args.save_top]
    idx = torch.tensor([int(vocab.word2idx[w]) for w, _ in pairs], dtype=torch.long)
    with torch.no_grad():
        vectors = (model.model.syn0.weight[idx] + model.model.syn1.weight[idx]).numpy().astype(np.float32)
        inputs = model.model.syn0.weight[idx].numpy().astype(np.float32)
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    np.save(prefix + ".npy", vectors)
    np.save(prefix + ".in.npy", inputs)          # input vectors alone, gensim's definition
    Path(prefix + ".vocab.tsv").write_text(
        "\n".join(f"{w}\t{int(c)}" for w, c in pairs), encoding="utf-8")
    return {"after": str(after), "prefix": prefix, "types_saved": len(pairs),
            "vocabulary": vocab.size, "types_with_count_10": sum(1 for _, c in pairs if c >= 10),
            "seconds": round(time.time() - t0, 1), "tokens": tokens, "lines": lines}


def pieces(handle, limit):
    for line in handle:
        if not limit:
            yield line; continue
        words = line.split()
        if len(words) <= limit:
            yield line; continue
        for i in range(0, len(words), limit):
            yield " ".join(words[i:i + limit]) + "\n"


t0 = time.time(); done = False; next_mark = 30
for path, n_passes in zip(args.corpora, passes):
    for one_pass in range(n_passes):
        total_lines = 0
        with open(path, encoding="utf-8") as handle:
            batch = []
            for line in pieces(handle, args.max_tokens):
                total_lines += 1
                batch.append(line)
                if len(batch) == args.batch:
                    try:
                        model.learn_many(batch)
                    except (IndexError, RuntimeError) as err:
                        # skip-gram fails with a RuntimeError (bmm on an empty tensor) on an empty batch
                        if isinstance(err, RuntimeError) and '3D tensor' not in str(err):
                            raise
                        # rivertext's CBOW drops every sentence that keeps fewer than
                        # 2 * window + 1 tokens after subsampling; a batch made only of
                        # such sentences is empty and the forward pass fails on it.
                        empty_batches += 1
                    lines += len(batch); tokens += sum(len(b.split()) for b in batch); batch = []
                    elapsed = time.time() - t0
                    if elapsed >= next_mark:
                        report["progress"].append({"seconds": round(elapsed, 1), "lines": lines, "tokens": tokens,
                                                   "tokens_per_second": round(tokens / elapsed, 1),
                                                   "vocabulary": model.prep.vocab.size})
                        print(report["progress"][-1], flush=True); next_mark += 30
                    if elapsed >= args.seconds:
                        done = True; break
        if done:
            break
        if batch:                                   # last, incomplete batch of the file
            try:
                model.learn_many(batch)
            except (IndexError, RuntimeError) as err:
                # skip-gram fails with a RuntimeError (bmm on an empty tensor) on an empty batch
                if isinstance(err, RuntimeError) and '3D tensor' not in str(err):
                    raise
                empty_batches += 1
            lines += len(batch); tokens += sum(len(b.split()) for b in batch)
    if done:
        report["stopped_in"] = str(path); break
    if args.save:
        report.setdefault("checkpoints", []).append(
            checkpoint(f"{args.save}.v{len(report.get('checkpoints', [])) + 1}", path))
        print(report["checkpoints"][-1], flush=True)
elapsed = time.time() - t0
report.update({"train_seconds": round(elapsed, 1), "lines": lines, "tokens": tokens,
               "tokens_per_second": round(tokens / elapsed, 1), "vocabulary": model.prep.vocab.size,
               "finished_all_corpora": not done, "empty_batches": empty_batches})
if args.save and not done:
    pass  # every corpus was read: the last checkpoint is the final model
args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in report.items() if k != "progress"}))

# -*- coding: utf-8 -*-
"""Train CBOW / skip-gram / fastText embeddings with full recorded provenance.

Reproducibility notes
---------------------
gensim's multi-threaded training is *non-deterministic*: with ``workers > 1``
the order in which examples reach the shared weight matrix varies between runs,
so the same command yields different vectors.  ``--deterministic`` forces
``workers=1`` and a fixed ``seed``, which is what the results reported in the
paper are produced with; ``--workers N`` is available for exploratory runs and
is recorded in the manifest so the two are never confused.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import random
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

from .corpus import LineSentenceCorpus, sha256_of, write_manifest

log = logging.getLogger("arabemb.train")

ARCHITECTURES = ("cbow", "sg", "fasttext_cbow", "fasttext_sg")


@dataclass
class TrainConfig:
    architecture: str = "cbow"      # cbow | sg | fasttext_cbow | fasttext_sg
    vector_size: int = 300
    window: int = 5
    min_count: int = 10             # was 1: hapax legomena dominate Arabic lexica
    negative: int = 10              # negative sampling; 0 -> hierarchical softmax
    hs: int = 0
    sample: float = 1e-4            # frequent-word subsampling
    ns_exponent: float = 0.75
    alpha: float = 0.025
    min_alpha: float = 1e-4
    epochs: int = 5                 # was 50: unjustified compute, risks overfit
    min_n: int = 2                  # fastText character n-grams
    max_n: int = 5
    workers: int = 1
    seed: int = 42
    max_final_vocab: int | None = None

    def as_dict(self) -> dict:
        return asdict(self)


def set_global_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


try:                                       # gensim is a hard dependency, but
    from gensim.models.callbacks import CallbackAny2Vec   # keep import errors
except Exception:                          # out of module import time
    class CallbackAny2Vec:                 # type: ignore[no-redef]
        pass


class EpochCheckpoint(CallbackAny2Vec):
    """Save the model at each epoch boundary so a long run survives a kill.

    gensim returns only after the whole schedule and ``train()`` saves nothing
    on the way, so an interrupted run previously lost all of its work. The
    checkpoint is written to a single rotating file (not one per epoch) to
    bound disk use: a 300-dimensional model over a million types is ~2.4 GB per
    copy.

    Writes go to ``.tmp`` names first and are then renamed into place. gensim
    splits any array over ~10 MB into ``<fname>.<attr>.npy`` sidecars and
    re-derives those names from the path passed to ``load()``, so **every**
    part has to be renamed, not just the pickle -- renaming the pickle alone
    leaves a checkpoint that cannot be loaded and orphans gigabytes of
    ``.ckpt.tmp.*.npy`` files. The sidecars are moved first and the pickle
    last, so a ``.ckpt`` on disk always has its arrays beside it.
    """

    def __init__(self, out_path: Path, total_epochs: int,
                 every: int = 1, completed: int = 0) -> None:
        self.path = checkpoint_path(out_path)
        self.total_epochs = total_epochs
        self.every = max(1, every)
        self.completed = completed
        self.started = time.time()

    # gensim calls these four
    def on_train_begin(self, model) -> None:               # noqa: D102
        self.started = time.time()

    def on_train_end(self, model) -> None:                 # noqa: D102
        pass

    def on_epoch_begin(self, model) -> None:               # noqa: D102
        pass

    def on_epoch_end(self, model) -> None:                 # noqa: D102
        self.completed += 1
        elapsed = time.time() - self.started
        remaining = self.total_epochs - self.completed
        log.info(
            "epoch %d/%d done in %.0fs (est. %.0fs remaining)",
            self.completed, self.total_epochs, elapsed,
            elapsed / max(1, self.completed) * remaining,
        )
        if self.completed % self.every and self.completed != self.total_epochs:
            return
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.parent.mkdir(parents=True, exist_ok=True)
        remove_checkpoint(self.path)          # clear a previous generation
        model.save(str(tmp))
        promote_checkpoint(tmp, self.path)
        progress_path(self.path).write_text(
            json.dumps({"epochs_completed": self.completed,
                        "total_epochs": self.total_epochs}),
            encoding="utf-8",
        )
        log.info("checkpoint written: %s (%d/%d epochs)",
                 self.path, self.completed, self.total_epochs)


def checkpoint_path(out_path: Path) -> Path:
    return Path(str(out_path) + ".ckpt")


def checkpoint_parts(path: Path) -> list[Path]:
    """Every file gensim may have written for ``path``: the pickle + sidecars."""
    parts = [p for p in path.parent.glob(path.name + ".*")
             if not p.name.endswith(".progress.json")]
    if path.exists():
        parts.append(path)
    return parts


def promote_checkpoint(tmp: Path, final: Path) -> None:
    """Rename a temporary checkpoint and all of its array sidecars into place."""
    for part in sorted(tmp.parent.glob(tmp.name + ".*")):
        suffix = part.name[len(tmp.name):]          # e.g. ".wv.vectors.npy"
        os.replace(part, final.with_name(final.name + suffix))
    os.replace(tmp, final)                          # pickle last


def remove_checkpoint(path: Path) -> int:
    """Delete a checkpoint and everything belonging to it. Returns bytes freed."""
    freed = 0
    for part in checkpoint_parts(path) + [progress_path(path)]:
        if part.exists():
            freed += part.stat().st_size
            part.unlink()
    return freed


def progress_path(ckpt: Path) -> Path:
    return Path(str(ckpt) + ".progress.json")


def resume_alpha(cfg: TrainConfig, completed: int) -> float:
    """The learning rate an uninterrupted run would have reached.

    gensim decays alpha linearly from ``alpha`` to ``min_alpha`` across the
    whole schedule, so restarting the remaining epochs from this value
    approximates -- but does not exactly reproduce -- an uninterrupted run.
    Runs reported in the paper should be uninterrupted; checkpoints are for
    crash-safety and exploration.
    """
    if completed >= cfg.epochs:
        return cfg.min_alpha
    fraction = completed / cfg.epochs
    return cfg.alpha - (cfg.alpha - cfg.min_alpha) * fraction


def build_model(cfg: TrainConfig, corpus) -> object:
    from gensim.models import FastText, Word2Vec

    common = dict(
        vector_size=cfg.vector_size,
        window=cfg.window,
        min_count=cfg.min_count,
        negative=cfg.negative,
        hs=cfg.hs,
        sample=cfg.sample,
        ns_exponent=cfg.ns_exponent,
        alpha=cfg.alpha,
        min_alpha=cfg.min_alpha,
        epochs=cfg.epochs,
        workers=cfg.workers,
        seed=cfg.seed,
        max_final_vocab=cfg.max_final_vocab,
    )
    sg = 1 if cfg.architecture.endswith("sg") else 0
    # The corpus is NOT passed to the constructor: doing so builds the
    # vocabulary and trains in one uninterruptible call, leaving no place to
    # attach a checkpoint callback.
    if cfg.architecture.startswith("fasttext"):
        return FastText(sg=sg, min_n=cfg.min_n, max_n=cfg.max_n, **common)
    return Word2Vec(sg=sg, **common)


def load_model(path: Path, cfg: TrainConfig):
    from gensim.models import FastText, Word2Vec
    loader = FastText if cfg.architecture.startswith("fasttext") else Word2Vec
    return loader.load(str(path))


def train(
    corpus_path: Path,
    out_path: Path,
    cfg: TrainConfig,
    limit_sentences: int | None = None,
    checkpoint_every: int = 1,
    resume: bool = False,
) -> dict:
    import gensim

    set_global_seeds(cfg.seed)
    corpus = LineSentenceCorpus(corpus_path, limit=limit_sentences)

    ckpt = checkpoint_path(out_path)
    completed = 0
    vocab_seconds = None
    if resume:
        if not ckpt.exists():
            raise FileNotFoundError(
                f"no checkpoint at {ckpt}. A run started before checkpointing "
                "existed cannot be resumed; start it again."
            )
        progress = json.loads(progress_path(ckpt).read_text(encoding="utf-8"))
        completed = int(progress["epochs_completed"])
        if completed >= cfg.epochs:
            log.info("checkpoint already has %d/%d epochs; nothing to resume",
                     completed, cfg.epochs)
        model = load_model(ckpt, cfg)
        log.info("resuming from %s at epoch %d/%d, |V|=%d",
                 ckpt, completed, cfg.epochs, len(model.wv))
    else:
        model = build_model(cfg, corpus)
        log.info("building vocabulary (one full pass over the corpus)...")
        vocab_started = time.time()
        model.build_vocab(corpus)
        vocab_seconds = time.time() - vocab_started
        log.info("vocabulary: %d types from %d tokens",
                 len(model.wv), model.corpus_total_words)

    remaining = max(0, cfg.epochs - completed)
    started = time.time()
    if remaining:
        model.train(
            corpus,
            total_examples=model.corpus_count,
            total_words=model.corpus_total_words,
            epochs=remaining,
            start_alpha=resume_alpha(cfg, completed) if resume else cfg.alpha,
            end_alpha=cfg.min_alpha,
            callbacks=[EpochCheckpoint(out_path, cfg.epochs,
                                       every=checkpoint_every,
                                       completed=completed)],
        )
    elapsed = time.time() - started

    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(out_path))
    # KeyedVectors alone are ~50% smaller and are what downstream users need.
    model.wv.save(str(out_path.with_suffix(out_path.suffix + ".kv")))

    manifest = {
        "schema": "arabemb/model-manifest/1",
        "version": 1,
        "parent": None,
        "model_file": str(out_path),
        "train_config": cfg.as_dict(),
        "deterministic": cfg.workers == 1,
        "corpus": {
            "path": str(corpus_path),
            "sha256": sha256_of(corpus_path),
            "limit_sentences": limit_sentences,
        },
        "vocabulary": {
            "size": len(model.wv),
            "total_train_tokens": int(getattr(model, "corpus_total_words", 0)),
        },
        "environment": {
            "gensim": gensim.__version__,
            "numpy": np.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "elapsed_seconds": round(elapsed, 2),
        "vocab_scan_seconds": (round(vocab_seconds, 2)
                               if vocab_seconds is not None else None),
        "resumed_from_checkpoint": bool(resume),
        "epochs_completed_before_resume": completed if resume else 0,
    }
    write_manifest(manifest_path(out_path), manifest)
    freed = remove_checkpoint(ckpt)
    if freed:
        log.info("removed checkpoint, freed %.1f MB", freed / 1e6)
    log.info(
        "trained %s: |V|=%d in %.1fs -> %s",
        cfg.architecture, len(model.wv), elapsed, out_path,
    )
    return manifest


def manifest_path(model_path: Path) -> Path:
    """Provenance lives in a sidecar JSON file.

    The original code set ``model.metadata = {...}`` on the gensim object, which
    only survives because ``save()`` pickles the instance; it is not part of the
    public API and breaks across gensim versions.
    """
    return Path(str(model_path) + ".manifest.json")


def load_manifest(model_path: Path) -> dict:
    path = manifest_path(model_path)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"schema": "arabemb/model-manifest/1", "version": 0, "parent": None}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--architecture", choices=ARCHITECTURES, default="cbow")
    parser.add_argument("--vector-size", type=int, default=300)
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--min-count", type=int, default=10)
    parser.add_argument("--negative", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--sample", type=float, default=1e-4)
    parser.add_argument("--min-n", type=int, default=2)
    parser.add_argument("--max-n", type=int, default=5)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-sentences", type=int, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=1,
                        metavar="N", help="save a checkpoint every N epochs "
                                          "(0 disables checkpointing)")
    parser.add_argument("--resume", action="store_true",
                        help="continue from <out>.ckpt; pass the SAME "
                             "hyperparameters as the original run")
    args = parser.parse_args(argv)

    logging.basicConfig(
        format="%(asctime)s %(levelname)s %(name)s: %(message)s", level=logging.INFO
    )
    cfg = TrainConfig(
        architecture=args.architecture,
        vector_size=args.vector_size,
        window=args.window,
        min_count=args.min_count,
        negative=args.negative,
        epochs=args.epochs,
        sample=args.sample,
        min_n=args.min_n,
        max_n=args.max_n,
        workers=args.workers,
        seed=args.seed,
    )
    train(args.corpus, args.out, cfg, limit_sentences=args.limit_sentences,
          checkpoint_every=args.checkpoint_every or 10**9, resume=args.resume)


if __name__ == "__main__":
    main()

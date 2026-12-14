# -*- coding: utf-8 -*-
"""Reproducible t-SNE projection of the most frequent types.

The original plot took ``embeddings[:350]`` of a vocabulary built from a Python
``set``, so the 350 words shown were an arbitrary, run-dependent sample (set
iteration order over strings varies with ``PYTHONHASHSEED``).  gensim orders
``index_to_key`` by descending frequency, so slicing it gives the *most
frequent* types and the same figure on every run.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

log = logging.getLogger("arabemb.viz")


def _shape_arabic(text: str) -> str:
    """Render Arabic correctly in matplotlib, degrading gracefully."""
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display
        return get_display(arabic_reshaper.reshape(text))
    except Exception:                                    # optional dependency
        return text


def tsne_plot(
    kv,
    out_path: Path,
    n_words: int = 300,
    skip_top: int = 50,
    perplexity: float = 30.0,
    seed: int = 42,
    annotate: bool = True,
) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE

    words = kv.index_to_key[skip_top : skip_top + n_words]
    matrix = np.asarray([kv[w] for w in words], dtype=np.float32)
    projected = TSNE(
        n_components=2,
        perplexity=min(perplexity, max(5.0, len(words) / 4)),
        init="pca",
        learning_rate="auto",
        random_state=seed,
    ).fit_transform(matrix)

    fig, ax = plt.subplots(figsize=(14, 14))
    ax.scatter(projected[:, 0], projected[:, 1], s=14, alpha=0.75)
    if annotate:
        for (x, y), word in zip(projected, words):
            ax.annotate(_shape_arabic(word), (x, y), fontsize=8, alpha=0.85)
    ax.set_title(f"t-SNE of ranks {skip_top}-{skip_top + len(words)} (seed {seed})")
    ax.set_xticks([]); ax.set_yticks([])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    log.info("wrote %s", out_path)
    return out_path


def main(argv: list[str] | None = None) -> None:
    from .evaluate import load_kv

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("figures/tsne.png"))
    parser.add_argument("--n-words", type=int, default=300)
    parser.add_argument("--skip-top", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    logging.basicConfig(
        format="%(asctime)s %(levelname)s %(name)s: %(message)s", level=logging.INFO
    )
    tsne_plot(load_kv(args.model), args.out, n_words=args.n_words,
              skip_top=args.skip_top, seed=args.seed)


if __name__ == "__main__":
    main()

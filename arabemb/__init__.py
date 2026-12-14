"""arabemb - reproducible Arabic word-embedding pipeline.

Modules
-------
normalize    : orthographic normalisation of Arabic text (independently toggleable steps)
corpus       : streaming, memory-bounded corpus readers and sentence segmentation
build_corpus : CLI - build a reproducible corpus variant + manifest
train        : CLI - train CBOW / skip-gram / fastText with recorded provenance
incremental  : CLI - versioned incremental update + embedding-drift measurement
evaluate     : CLI - intrinsic (similarity / analogy / lexicon) + extrinsic evaluation
viz          : reproducible t-SNE projection of the most frequent types
"""

__version__ = "1.0.0"

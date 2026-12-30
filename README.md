# arabemb

Code, tests, manifests and result files for the paper

> **Incremental Updating of Arabic Word Embeddings: Stability, Vocabulary Loss, and a Size-Matched Corpus Study**
> Mohamed Bouzahir, Youness Louahi, Abdelkaher Ait Abdelouahad, Mohamed Nabil.
> Submitted to the *International Journal of Intelligent Engineering and Systems*.

The study trains static Arabic word embeddings (word2vec CBOW, skip-gram and a subword model, with gensim 4.4.0) at a matched budget of 16 million tokens, and measures what happens when a model is extended with new text instead of being retrained.

Contact: Mohamed Bouzahir, bouzahir.m@ucd.ac.ma

## What is in this repository

| Path | Content |
|---|---|
| `arabemb/` | The package: normalisation, corpus building (including the paired build of the two diacritization arms), training, incremental updating with three vocabulary rules, drift and fidelity measures, evaluation. |
| `scripts/` | The drivers of the study and every analysis script. |
| `tests/` | 81 tests. |
| `configs/` | Corpus specifications: which source files go into each composition. |
| `build/`, `build_rev/` | Corpus manifests only (no text): normaliser flags, sentence and token counts per source, SHA-256 of each corpus. `build_rev/streams.json` holds the increment assignments and the admission counts of each vocabulary rule. |
| `models/`, `models_rev/` | Model manifests only (no vectors): full training configuration, seed, digest of the corpus used, vocabulary size, library versions, wall-clock time. |
| `reports/` | Every result file behind the paper, as written by the scripts. |
| `eval/`, `eval_rev/` | The frequency-stratified clitic probes, the source record of the public benchmarks (`SOURCES.json`: URL, commit and SHA-256 of each file), and the manifest of the classical genre task (book identifier, subject line, position and overlap of each passage). |
| `requirements.txt` | Pinned direct dependencies. |
| `requirements.lock.txt` | Full environment of the study (Python 3.12.3). |
| `requirements-rivertext.lock.txt` | Separate environment used only for the RiverText baseline. |

### Where the results are

| Path | Content |
|---|---|
| `reports/revision/summary.md`, `summary.json` | Collated results of the revision runs. Start here. |
| `reports/revision/audit/` | Pairing of the two diacritization arms, the anchor list (`anchors.txt`), overlap of the sentiment test set with the training text. |
| `reports/revision/timing_r3/` | All cost figures of the paper, from one timing session (26 Dec 2026): the three update rules, the six schedules and retraining, three repeats on one machine. `summary.md` and `summary.json` give the means with two clock boundaries; `state.tsv` records the power state, load and speed of every job. Written by `scripts/rev_timing_round3.sh` and `scripts/rev_timing_round3_collect.py`. It replaces the earlier session `reports/revision/timing/` (stage 1 of `scripts/revision.sh`), which is no longer in the tree. |
| `reports/revision/chains/` | One file per update chain: base seed, stream order, vocabulary rule and schedule; includes the controls and the skip-gram chains. |
| `reports/revision/grid_pass/`, `eval_grid/`, `grid_finish/` | Item-level evaluation of the grid of models on shared item sets, with the stored predictions and folds of the classification runs. |
| `reports/revision/eval_draw1/`, `eval_draw2/` | The two additional corpus draws. |
| `reports/revision/classical/` | The classical genre task. |
| `reports/revision/clitic_bands/` | Clitic-variant contrasts with bootstrap intervals. |
| `reports/revision/fidelity_fixedset/` | Agreement with the retrained model on a fixed set of types. |
| `reports/revision/rivertext/` | The RiverText baseline. |
| `reports/finish/`, `reports/eval/`, `reports/*.json` | The study as first submitted. `reports/finish_container/` holds the same results as first computed on a second machine. |

## What is not in this repository, and why

- **Raw text.** The lexicographic and book collections are not redistributed, because their redistribution terms could not be established. The corpus manifests name every source file and give the digest of every corpus, so the corpora can be rebuilt from the same editions and checked.
- **Benchmark files.** The LABR book reviews, the synonym and analogy data of Allahim and Cherif, and the OpenITI corpus belong to their authors. `scripts/fetch_eval.py` downloads the first two and records their digests; `scripts/build_classical_task.py` rebuilds the classical task from the OpenITI release.
- **Trained vectors and corpora.** About 70 GB. Available from the corresponding author on request.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest      # or: pip install -r requirements.lock.txt
python -m pytest -q tests                   # 81 tests
```

## Run the whole pipeline without the data

The raw text cannot be shared, so a synthetic fixture exercises every stage: corpus building, the paired arms, training, the three update rules, replay, the controls, evaluation and collation.

```bash
bash scripts/selftest.sh            # a few minutes; works in a temporary folder
```

The text is random, so the numbers mean nothing. The script checks that every stage runs, that the two arms are strictly paired, that the vocabulary of each chain equals what the counting predicts, and that the anchors do not move.

## Rebuild the study from the data

Place the sources as the specifications in `configs/` expect (`root` is resolved relative to the specification file), then:

```bash
python scripts/fetch_eval.py                 # public benchmarks, with digests
bash scripts/run_experiments.sh              # corpora and the grid of models
bash scripts/finish_paper.sh                 # evaluation, seed floor, vocabulary rules
bash scripts/revision.sh --plan              # list the revision jobs
bash scripts/revision.sh                     # run or resume them
```

`scripts/revision.sh` describes its stages and switches in its header. Every job is skipped when its output exists, so an interrupted run resumes. After a rebuild, compare the SHA-256 in the new corpus manifests with those in `build/` and `build_rev/`.

All training uses one worker thread and a fixed seed. gensim is deterministic only in that mode.

The RiverText baseline uses its own environment (`requirements-rivertext.lock.txt`); see `scripts/rev_rivertext_trial.py`, `scripts/rev_rivertext_runs.sh` and `scripts/rev_rivertext_eval.py`.

## Licence

The code is released under the MIT licence (see `LICENSE`). The result files and manifests may be reused with attribution to the paper. Third-party data keep the terms of their authors.

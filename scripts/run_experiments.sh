#!/usr/bin/env bash
# Full experimental grid: corpus composition x diacritisation x architecture,
# then the incremental-update study.
#
# Everything is resumable: each step is skipped if its output already exists,
# so re-running after a failure picks up where it stopped.
#
# Environment overrides:
#   COMPOSITIONS   which corpora to build and train   (default: news lexicon mixed)
#   TOKEN_BUDGET   matched corpus size in tokens      (default: 16000000; 0 = natural size)
#   ARCHITECTURES  which models to train              (default: cbow sg fasttext_cbow)
#   WORKERS        1 = deterministic (required for reported runs)
#   MODELS/REPORTS output directories -- point a fast exploratory pass and a
#                  later deterministic pass at different ones, since a model
#                  that already exists is never retrained
#   SEED DIM EPOCHS MIN_COUNT
set -euo pipefail

SEED=${SEED:-42}
WORKERS=${WORKERS:-1}
DIM=${DIM:-300}
EPOCHS=${EPOCHS:-5}
MIN_COUNT=${MIN_COUNT:-10}
TOKEN_BUDGET=${TOKEN_BUDGET:-16000000}
COMPOSITIONS=${COMPOSITIONS:-"news lexicon mixed"}
ARCHITECTURES=${ARCHITECTURES:-"cbow sg fasttext_cbow"}
BUILD=${BUILD:-build}
MODELS=${MODELS:-models}
REPORTS=${REPORTS:-reports}
EVAL=${EVAL:-eval}

mkdir -p "$BUILD" "$MODELS" "$REPORTS" figures

echo "compositions : $COMPOSITIONS"
echo "architectures: $ARCHITECTURES"
echo "budget       : $TOKEN_BUDGET tokens | workers: $WORKERS | seed: $SEED"
echo "output       : $MODELS/ $REPORTS/"
if [ "$WORKERS" -ne 1 ]; then
  echo
  echo "NOTE: workers=$WORKERS -- training is NOT reproducible (thread"
  echo "      interleaving varies per run). Every manifest will record"
  echo "      deterministic:false. Fine for exploration; reported runs need"
  echo "      WORKERS=1, into a separate MODELS/ directory."
fi

case " $COMPOSITIONS " in
  *" mixed "*)
    cat >&2 <<'WARN'

NOTE: `mixed` uses proportional allocation, which preserves the collection's
      natural imbalance -- on this data that is ~91% books, ~5% lexicon,
      ~4% news. It is therefore close to a books-only corpus, and it does not
      isolate "lexicon added to news". For a genre-balanced blend use:
          COMPOSITIONS="news lexicon books balanced" bash scripts/run_experiments.sh

WARN
    ;;
esac

# ---- 1. Corpora ---------------------------------------------------------- #
budget_args_for() {           # compositions with declared weights need weight mode
  local comp="$1" args=""
  if [ "$TOKEN_BUDGET" -gt 0 ]; then
    args="--token-budget $TOKEN_BUDGET --budget-seed $SEED"
    case "$comp" in balanced) args="$args --budget-mode weight" ;; esac
  fi
  echo "$args"
}

for composition in $COMPOSITIONS; do
  for preset in shakl noshakl; do
    out="$BUILD/${composition}.${preset}.txt"
    [ -f "$out" ] || python -m arabemb.build_corpus \
      --spec "configs/corpus_${composition}.json" --preset "$preset" \
      --out "$out" $(budget_args_for "$composition")
  done
done

# Abort if the budget did not actually equalise the compositions being compared.
python - "$BUILD" $COMPOSITIONS <<'PYCHECK'
import json, os, sys
build, comps = sys.argv[1], sys.argv[2:]
sizes = {}
for comp in comps:
    for arm in ("shakl", "noshakl"):
        path = os.path.join(build, f"{comp}.{arm}.txt.manifest.json")
        if os.path.exists(path):
            sizes[f"{comp}.{arm}"] = json.load(open(path, encoding="utf-8"))["tokens"]
if not sizes:
    sys.exit("no corpus manifests found")
for name, n in sorted(sizes.items()):
    print(f"  {name:28s} {n:>12,} tokens")
lo, hi = min(sizes.values()), max(sizes.values())
if lo and hi / lo > 1.2:
    sys.exit(f"ERROR: corpora differ by {hi/lo:.1f}x -- rebuild with a matched budget")
print(f"corpora matched within {hi/max(lo,1):.2f}x")
PYCHECK

# ---- 2. Evaluation data: use whatever exists ----------------------------- #
# Missing evaluation sets must not abort a multi-hour training grid, and a
# report must never silently omit a metric it was expected to contain.
EVAL_ARGS=""
[ -f "$EVAL/similarity.tsv"    ] && EVAL_ARGS="$EVAL_ARGS --similarity $EVAL/similarity.tsv"
[ -f "$EVAL/analogy.txt"       ] && EVAL_ARGS="$EVAL_ARGS --analogy $EVAL/analogy.txt"
[ -f "$EVAL/lexicon_probe.tsv" ] && EVAL_ARGS="$EVAL_ARGS --lexicon-probe $EVAL/lexicon_probe.tsv --drop-variants"
[ -d "$EVAL/classification"    ] && EVAL_ARGS="$EVAL_ARGS --classification-dir $EVAL/classification"
if [ -z "$EVAL_ARGS" ]; then
  echo
  echo "NOTE: $EVAL/ is empty -- models will be trained but only vocabulary"
  echo "      statistics and clitic-variant rates will be reported. Add the"
  echo "      evaluation sets and re-run; training is skipped for models that"
  echo "      already exist, so only evaluation repeats."
  echo
fi
PROBES=${PROBES:-"العلم الشعر المعجم الذكاء الحاسوب"}

# ---- 3. Training grid ---------------------------------------------------- #
for composition in $COMPOSITIONS; do
  for preset in shakl noshakl; do
    for arch in $ARCHITECTURES; do
      model="$MODELS/${composition}.${preset}.${arch}.model"
      [ -f "$model" ] || python -m arabemb.train \
        --corpus "$BUILD/${composition}.${preset}.txt" --out "$model" \
        --architecture "$arch" --vector-size "$DIM" --window 5 \
        --min-count "$MIN_COUNT" --negative 10 --epochs "$EPOCHS" \
        --workers "$WORKERS" --seed "$SEED"

      python -m arabemb.evaluate --model "${model}.kv" $EVAL_ARGS \
        --variant-report $PROBES \
        --out "$REPORTS/${composition}.${preset}.${arch}.json"
    done
  done
done

# ---- 3b. Consistency check ----------------------------------------------- #
# A model that already exists is never retrained, so a leftover from an earlier
# run can silently occupy a grid cell. Every manifest records its corpus digest,
# so this is checkable exactly.
python scripts/check_grid.py --models "$MODELS" --build "$BUILD" --strict

# ---- 4. Incremental-update study ----------------------------------------- #
# Base = lexicon; increments = three DISJOINT slices of the news corpus.
# Interleaving by line number (rather than taking three leading blocks) keeps
# each slice representative of the whole, so drift between versions reflects
# the update protocol and not a topic shift down the file.
NEWS="$BUILD/news.noshakl.txt"
if [ -f "$NEWS" ]; then
  for slice in 1 2 3; do
    out="$BUILD/increment_${slice}.txt"
    [ -f "$out" ] || awk -v s="$slice" 'NR % 3 == (s % 3)' "$NEWS" > "$out"
    echo "increment $slice: $(wc -w < "$out") tokens"
  done

  # Reference point: retrain from scratch on exactly base + all increments,
  # which is what the incremental chain has seen by its final version.
  union="$BUILD/lexicon_plus_news.noshakl.txt"
  if [ ! -f "$union" ]; then
    cat "$BUILD/lexicon.noshakl.txt" "$BUILD/increment_1.txt" \
        "$BUILD/increment_2.txt" "$BUILD/increment_3.txt" > "$union"
    # Give the concatenated corpus the same provenance record as a built one,
    # so it is traceable and check_grid.py can verify against a manifest.
    python - "$union" <<'PYMANIFEST'
import hashlib, json, sys
from pathlib import Path
path = Path(sys.argv[1])
digest = hashlib.sha256()
sentences = tokens = 0
with open(path, "rb") as handle:
    while block := handle.read(1 << 20):
        digest.update(block)
with open(path, encoding="utf-8") as handle:
    for line in handle:
        parts = line.split()
        if parts:
            sentences += 1
            tokens += len(parts)
Path(str(path) + ".manifest.json").write_text(json.dumps({
    "output": str(path),
    "output_sha256": digest.hexdigest(),
    "sentences": sentences,
    "tokens": tokens,
    "built_by": "run_experiments.sh: concatenation of lexicon.noshakl.txt "
                "and increments 1-3",
    "_stats_note": "concatenated, not deduplicated against the base corpus",
}, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"wrote manifest for {path.name}: {sentences:,} sentences, {tokens:,} tokens")
PYMANIFEST
  fi

  current="$MODELS/lexicon.noshakl.cbow.model"
  for slice in 1 2 3; do
    next="$MODELS/lexicon.noshakl.cbow.v$((slice + 1)).model"
    [ -f "$next" ] || python -m arabemb.incremental --model "$current" \
      --corpus "$BUILD/increment_${slice}.txt" \
      --epochs 3 --start-alpha 0.005 --end-alpha 0.0001
    python -m arabemb.evaluate --model "${next}.kv" $EVAL_ARGS \
      --variant-report $PROBES \
      --out "$REPORTS/incremental.v$((slice + 1)).json"
    current="$next"
  done

  ref="$MODELS/retrained_from_scratch.model"
  [ -f "$ref" ] || python -m arabemb.train --corpus "$union" --out "$ref" \
    --architecture cbow --vector-size "$DIM" --min-count "$MIN_COUNT" \
    --epochs "$EPOCHS" --workers "$WORKERS" --seed "$SEED"
  python -m arabemb.evaluate --model "${ref}.kv" $EVAL_ARGS \
    --variant-report $PROBES --out "$REPORTS/retrained_from_scratch.json"
else
  echo "skipping the incremental study: $NEWS not built"
fi

python scripts/collect_results.py --reports "$REPORTS" --out "$REPORTS/table.tex" || true
echo "done. reports in $REPORTS/"

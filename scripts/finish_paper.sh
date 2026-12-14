#!/usr/bin/env bash
# Everything the paper still needs, in one resumable run. No grid retraining.
#
#   1. download + convert the evaluation sets            (eval/)
#   2. draw frequency-stratified clitic probes            (eval/probes.json)
#   3. evaluate the 18 grid models + chain + reference    (reports/eval/)
#   4. seed-variance floor: retrain the base under 4 more seeds
#   5. incremental chains with cumulative thresholding (with / without replay),
#      a no-new-data control, and comparison with the retrained reference
#   6. collate                                            (reports/finish/)
#
# Steps are skipped when their output exists. Environment:
#   SKIP_FETCH=1   keep eval/ as is          SKIP_STUDY=1  skip steps 4-5
#   FORCE_EVAL=1   re-evaluate models whose report already exists
#   SEEDS="1 2 3 4" extra seeds, step 4    WORKERS=1     (leave at 1)
set -euo pipefail
cd "$(dirname "$0")/.."

BUILD=${BUILD:-build}; MODELS=${MODELS:-models}; EVAL=${EVAL:-eval}
OUT=${OUT:-reports/finish}; SEEDS=${SEEDS:-"1 2 3 4"}; WORKERS=${WORKERS:-1}
BASE="$MODELS/lexicon.noshakl.cbow.model"
REF="$MODELS/retrained_from_scratch.model"
mkdir -p "$EVAL" "$OUT" reports/eval

step() { echo; echo "==== $* ===="; }

step "1/6 evaluation data"
if [ "${SKIP_FETCH:-0}" != 1 ]; then
  python scripts/fetch_eval.py --out "$EVAL" || true
fi

step "2/6 probes"
[ -f "$EVAL/probes.json" ] || python scripts/build_probes.py \
  --models $(ls "$MODELS"/*.model.kv | grep -E '/(news|lexicon|mixed)\.(shakl|noshakl)\.(cbow|sg|fasttext_cbow)\.model\.kv$') \
  --out "$EVAL/probes.json"

step "3/6 evaluation (grid + chain + reference)"
force=""; [ "${FORCE_EVAL:-0}" = 1 ] && force="--force"
python scripts/eval_all.py --models "$MODELS" --eval "$EVAL" --out reports/eval $force \
  --extra "$MODELS"/lexicon.noshakl.cbow.v2.model.kv "$MODELS"/lexicon.noshakl.cbow.v3.model.kv \
          "$MODELS"/lexicon.noshakl.cbow.v4.model.kv "$REF.kv"

if [ "${SKIP_STUDY:-0}" != 1 ]; then
  step "4/6 seed variance (base model, seeds: 42 $SEEDS)"
  seed_models="$BASE.kv"
  for s in $SEEDS; do
    m="$MODELS/seeds/lexicon.noshakl.cbow.seed$s.model"
    [ -f "$m" ] || python -m arabemb.train --corpus "$BUILD/lexicon.noshakl.txt" \
      --out "$m" --architecture cbow --vector-size 300 --window 5 --min-count 10 \
      --negative 10 --epochs 5 --workers "$WORKERS" --seed "$s"
    seed_models="$seed_models $m.kv"
  done
  [ -f "$OUT/seed_variance.json" ] || python scripts/compare_models.py \
    --models $seed_models --out "$OUT/seed_variance.json"

  step "5/6 cumulative-threshold chains"
  HIST="$BUILD/lexicon.noshakl.txt"
  for variant in cum cumreplay; do
    flags="--threshold cumulative"; [ "$variant" = cumreplay ] && flags="$flags --replay"
    current="$BASE"; history="$HIST"
    for slice in 1 2 3; do
      next="$MODELS/chains/lexicon.noshakl.cbow.$variant.v$((slice + 1)).model"
      [ -f "$next" ] || python -m arabemb.incremental --model "$current" \
        --corpus "$BUILD/increment_${slice}.txt" --out "$next" \
        --epochs 3 --start-alpha 0.005 --end-alpha 0.0001 $flags --history $history
      current="$next"; history="$history $BUILD/increment_${slice}.txt"
    done
  done
  # control: an "update" that brings no new text (a third of the base corpus)
  ctrl_corpus="$BUILD/control_base_third.txt"
  [ -f "$ctrl_corpus" ] || awk 'NR % 3 == 1' "$BUILD/lexicon.noshakl.txt" > "$ctrl_corpus"
  ctrl="$MODELS/chains/lexicon.noshakl.cbow.control.v2.model"
  [ -f "$ctrl" ] || python -m arabemb.incremental --model "$BASE" --corpus "$ctrl_corpus" \
    --out "$ctrl" --epochs 3 --start-alpha 0.005 --end-alpha 0.0001

  # ceiling: the retrained reference under a second seed
  ref2="$MODELS/seeds/retrained_from_scratch.seed1.model"
  [ -f "$ref2" ] || python -m arabemb.train --corpus "$BUILD/lexicon_plus_news.noshakl.txt" \
    --out "$ref2" --architecture cbow --vector-size 300 --window 5 --min-count 10 \
    --negative 10 --epochs 5 --workers "$WORKERS" --seed 1

  [ -f "$OUT/vocab_recovery.json" ] || python scripts/vocab_recovery.py \
    --reference "$REF.kv" --baseline "$MODELS/lexicon.noshakl.cbow.v4.model.kv" \
    --base "$BASE.kv" --reference-other-seed "$ref2.kv" \
    --candidate cumulative="$MODELS/chains/lexicon.noshakl.cbow.cum.v4.model.kv" \
    --candidate cumulative_replay="$MODELS/chains/lexicon.noshakl.cbow.cumreplay.v4.model.kv" \
    --out "$OUT/vocab_recovery.json"

  python - "$MODELS" "$OUT/chain.json" <<'PY'
import json, sys
from pathlib import Path
models, out = Path(sys.argv[1]), Path(sys.argv[2])
rows = {}
names = {"per_increment": "lexicon.noshakl.cbow.v{v}.model",
         "cumulative": "chains/lexicon.noshakl.cbow.cum.v{v}.model",
         "cumulative_replay": "chains/lexicon.noshakl.cbow.cumreplay.v{v}.model",
         "control_no_new_text": "chains/lexicon.noshakl.cbow.control.v{v}.model"}
for name, pattern in names.items():
    for v in (2, 3, 4):
        path = models / (pattern.format(v=v) + ".manifest.json")
        if path.exists():
            m = json.loads(path.read_text(encoding="utf-8"))
            rows.setdefault(name, {})[f"v{v}"] = {
                "vocabulary": m["vocabulary"]["size"], "update": m["update"],
                "drift": {k: val for k, val in m.get("drift", {}).items()
                          if k != "stability_interpretation"}}
out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
print("wrote", out)
PY
fi

step "6/6 collate"
python scripts/collect_finish.py --reports reports/eval --eval "$EVAL" --out "$OUT"
if [ -f "$OUT/chain.json" ] && [ -f "$OUT/seed_variance.json" ]; then
  python scripts/plot_drift.py --finish "$OUT" --out figures/fig_drift.pdf || true
fi
echo
echo "Done. The numbers for the paper are in $OUT/summary.json"

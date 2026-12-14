#!/usr/bin/env bash
# Everything the IJIES revision needs to rerun, in one resumable command.
#
#   bash scripts/revision.sh              # all stages
#   STAGES="0" bash scripts/revision.sh   # only the checks (about 15 minutes)
#   bash scripts/revision.sh --plan       # list the jobs, run nothing
#
# Nothing of the submitted study is modified: new corpora go to build_rev/,
# new models to models_rev/, reports to reports/revision/.  Every job is
# skipped when its output exists, so an interrupted run resumes where it
# stopped; a failed job is listed at the end and retried on the next run.
#
# Stages
#   0  checks: paired rebuild of the two diacritization arms and pairing
#      audit, increment streams and admission tables, anchor lists, overlap
#      of the sentiment test set with the training text          [reviewer 1]
#   1  timings: three update rules and retraining, back to back, repeated,
#      NOTHING ELSE RUNNING on the machine                       [R1.1]
#   2  chains: base seeds x stream orders x rules, and a sweep of the update
#      schedule (start rate x epochs)                            [R2.2]
#   3  controls: updates on old text only, exposure-matched replay, the
#      "no update" and "retrained under another seed" rows       [R2.3, R2.4]
#   4  the same study with skip-gram                             [R2.1]
#   5  grid: diacritized models retrained on the paired corpora, two more
#      corpus draws per CBOW cell, a genre-balanced mixture, item-level
#      evaluation                                                [R1.5, R1.6, R2.5, R2.6]
#   6  collate into reports/revision/summary.{json,md}
#
# Environment
#   STAGES="0 1 2 3 4 5 6"   JOBS=<parallel jobs, default from cores and RAM>
#   SEEDS="42 1 2 3 4"       ORDERS="A B C D"      TIMING_REPEATS=3
#   SWEEP_SEEDS="42 1"       SWEEP_ALPHAS="0.005 0.01 0.025"  SWEEP_EPOCHS="3 5"
#   SG_SEEDS="42 1 2"        SG_ORDERS="A"         DRAW_SEEDS="1 2"
#   SKIP_BALANCED=1          skip the genre-balanced mixture
#   SKIP_FASTTEXT=1          skip the subword models of stage 5
#   KEEP_SEEDS="42 1"        final vectors kept for these seeds (order A)
#   MIN_FREE_GB=35           refuse to start with less free disk
set -uo pipefail
cd "$(dirname "$0")/.."

PLAN=0; [ "${1:-}" = "--plan" ] && PLAN=1
STAGES=${STAGES:-"0 1 2 3 4 5 6"}
BUILD=${BUILD:-build}; MODELS=${MODELS:-models}; EVAL=${EVAL:-eval}
BR=${BUILD_REV:-build_rev}; MR=${MODELS_REV:-models_rev}; OUT=${OUT:-reports/revision}
EVR=${EVAL_REV:-eval_rev}; LOGS=${LOGS:-logs/revision}
SEEDS=${SEEDS:-"42 1 2 3 4"}; ORDERS=${ORDERS:-"A B C D"}
RULES=${RULES:-"increment cumulative replay"}
SWEEP_SEEDS=${SWEEP_SEEDS:-"42 1"}; SWEEP_ALPHAS=${SWEEP_ALPHAS:-"0.005 0.01 0.025"}
SWEEP_EPOCHS=${SWEEP_EPOCHS:-"3 5"}; TIMING_REPEATS=${TIMING_REPEATS:-3}
SG_SEEDS=${SG_SEEDS:-"42 1 2"}; SG_ORDERS=${SG_ORDERS:-"A"}
DRAW_SEEDS=${DRAW_SEEDS:-"1 2"}; KEEP_SEEDS=${KEEP_SEEDS:-"42 1"}
COMPOSITIONS=${COMPOSITIONS:-"news lexicon mixed"}
ARCHITECTURES=${ARCHITECTURES:-"cbow sg fasttext_cbow"}
TOKEN_BUDGET=${TOKEN_BUDGET:-16000000}; MIN_FREE_GB=${MIN_FREE_GB:-35}
TRAIN_ARGS="--vector-size 300 --window 5 --min-count 10 --negative 10 --epochs 5 --workers 1"
UPDATE_ARGS="--epochs 3 --start-alpha 0.005 --end-alpha 0.0001"

CORES=$(nproc 2>/dev/null || echo 2)
MEM_GB=$(awk '/MemAvailable/ {printf "%d", $2 / 1048576}' /proc/meminfo 2>/dev/null || echo 8)
auto=$(( CORES / 2 < MEM_GB / 3 ? CORES / 2 : MEM_GB / 3 ))
[ "$auto" -lt 1 ] && auto=1; [ "$auto" -gt 6 ] && auto=6
JOBS=${JOBS:-$auto}
heavy=$(( MEM_GB / 12 )); [ "$heavy" -lt 1 ] && heavy=1; [ "$heavy" -gt 2 ] && heavy=2
[ "$heavy" -gt "$JOBS" ] && heavy=$JOBS
JOBS_HEAVY=${JOBS_HEAVY:-$heavy}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2} OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}

mkdir -p "$BR" "$MR" "$OUT" "$LOGS"
FAILED="$OUT/failed_jobs.txt"; : > "$FAILED"
BASE_CORPUS="$BUILD/lexicon.noshakl.txt"
UNION="$BUILD/lexicon_plus_news.noshakl.txt"
REF="$MODELS/retrained_from_scratch.model"
REF2="$MODELS/seeds/retrained_from_scratch.seed1.model"
CLS=$(ls -d "$EVAL"/classification_* 2>/dev/null | tr '\n' ' ')

say()  { echo; echo "==== $(date '+%H:%M') $* ===="; }
has()  { case " $STAGES " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
die()  { echo "ERROR: $*" >&2; exit 1; }

base_model() {            # CBOW base trained under seed $1
  if [ "$1" = 42 ]; then echo "$MODELS/lexicon.noshakl.cbow.model"
  else echo "$MODELS/seeds/lexicon.noshakl.cbow.seed$1.model"; fi
}
sg_base() {
  if [ "$1" = 42 ]; then echo "$MODELS/lexicon.noshakl.sg.model"
  else echo "$MR/sg/lexicon.noshakl.sg.seed$1.model"; fi
}
stream() {                # increments of stream order $1
  case "$1" in
    A) echo "$BR/stream_interleaved_1.txt $BR/stream_interleaved_2.txt $BR/stream_interleaved_3.txt" ;;
    B) echo "$BR/stream_interleaved_3.txt $BR/stream_interleaved_1.txt $BR/stream_interleaved_2.txt" ;;
    C) echo "$BR/stream_blocks_1.txt $BR/stream_blocks_2.txt $BR/stream_blocks_3.txt" ;;
    D) echo "$BR/stream_blocks_3.txt $BR/stream_blocks_2.txt $BR/stream_blocks_1.txt" ;;
    *) die "unknown stream order $1" ;;
  esac
}
keep_flag() {             # --keep-final for the seeds worth keeping, order A
  case " $KEEP_SEEDS " in *" $1 "*) [ "$2" = A ] && echo "--keep-final $MR/final/$3.kv" ;; esac
}

# ---- job queue ------------------------------------------------------------ #
QUEUE=""
queue_new() { QUEUE="$OUT/.queue.$1"; : > "$QUEUE"; }
add() {                   # add <tag> <output that marks the job done> <command...>
  local tag="$1" done_file="$2"; shift 2
  [ -e "$done_file" ] && return 0
  printf '%s\t%s\n' "$tag" "$*" >> "$QUEUE"
}
run_queue() {             # run_queue <parallel jobs>
  local parallel="$1" total running=0 n=0 tag cmd
  total=$(wc -l < "$QUEUE")
  if [ "$total" -eq 0 ]; then echo "nothing to do"; return 0; fi
  if [ "$PLAN" = 1 ]; then
    echo "$total job(s), $parallel at a time:"; cut -f1 "$QUEUE" | sed 's/^/  /'; return 0
  fi
  echo "$total job(s), $parallel at a time; logs in $LOGS/"
  while IFS=$'\t' read -r tag cmd; do
    n=$((n + 1))
    echo "  [$n/$total] $(date '+%H:%M') $tag"
    ( bash -c "$cmd" > "$LOGS/$tag.log" 2>&1 || echo "$tag" >> "$FAILED" ) &
    running=$((running + 1))
    if [ "$running" -ge "$parallel" ]; then wait -n; running=$((running - 1)); fi
  done < "$QUEUE"
  wait
}
chain() {                 # chain <tag> <base model> <rule> <reference> <extra args...>
  local tag="$1" base="$2" rule="$3" ref="$4"; shift 4
  echo "python scripts/rev_chain.py --tag $tag --base $base --rule $rule" \
       "${ref:+--reference $ref.kv} --classification $CLS --scratch $MR/scratch" \
       "--out $OUT/chains/$tag.json $*"
}
train_cmd() {             # train_cmd <corpus> <model> <architecture> <seed>
  echo "python -m arabemb.train --corpus $1 --out $2 --architecture $3 --seed $4 $TRAIN_ARGS"
}
slim() {                  # keep only the .kv of a model that can be retrained
  echo "rm -f $1.wv.vectors_ngrams.npy $1.wv.vectors_vocab.npy $1.wv.vectors.npy $1.syn1neg.npy"
}

# ---- preflight ------------------------------------------------------------ #
echo "cores $CORES | free memory ${MEM_GB} GB | parallel jobs $JOBS (subword models: $JOBS_HEAVY)"
echo "stages: $STAGES | seeds: $SEEDS | orders: $ORDERS"
python -c "import gensim, sklearn, scipy" 2>/dev/null \
  || die "activate the environment first:  source .venv/bin/activate"
for f in "$BASE_CORPUS" "$UNION" "$BUILD/news.noshakl.txt" "$(base_model 42)" "$REF.kv"; do
  [ -e "$f" ] || die "missing $f (run from code/arabemb, after the submitted study)"
done
[ -n "$CLS" ] || echo "NOTE: no $EVAL/classification_* folder -- chains will have no sentiment column"
if [ "$PLAN" = 0 ]; then
  free_gb=$(df -Pk . | awk 'NR == 2 {printf "%d", $4 / 1048576}')
  echo "free disk: ${free_gb} GB (a full run writes about 30 GB)"
  if [ "$free_gb" -lt "$MIN_FREE_GB" ] && [ "${FORCE:-0}" != 1 ]; then
    die "less than ${MIN_FREE_GB} GB free. Free some space, or run fewer stages, or set FORCE=1."
  fi
fi

# ========================================================================== #
if has 0; then
  say "stage 0: checks"
  mkdir -p "$OUT/audit"
  if [ "$PLAN" = 0 ]; then
    # 0a. the two diacritization arms as a strictly paired sample
    for c in $COMPOSITIONS; do
      if [ ! -f "$BR/$c.shakl.txt.manifest.json" ]; then
        python -m arabemb.paired --spec "configs/corpus_$c.json" --out-prefix "$BR/$c" \
          --token-budget "$TOKEN_BUDGET" --budget-seed 42 \
          --same-as "$BUILD/$c.noshakl.txt.manifest.json" > "$LOGS/paired.$c.log" 2>&1
        code=$?
        if [ "$code" = 3 ]; then
          die "the paired build of '$c' does not reproduce $BUILD/$c.noshakl.txt. The raw sources changed since the submitted study. Stop and report this (see $LOGS/paired.$c.log)."
        elif [ "$code" != 0 ]; then
          echo "NOTE: paired build of '$c' failed (raw sources not found?) -- see $LOGS/paired.$c.log"
          echo "      Stages 1-4 do not need it; stage 5 does."
          rm -f "$BR/$c.shakl.txt.manifest.json"
          continue
        fi
      fi
      [ -f "$OUT/audit/pairing.$c.json" ] || python scripts/rev_audit.py pairing \
        --a "$BR/$c.noshakl.txt" --b "$BR/$c.shakl.txt" \
        --independent-b "$BUILD/$c.shakl.txt" --out "$OUT/audit/pairing.$c.json" \
        > "$LOGS/pairing.$c.log" 2>&1 || echo "$c: pairing audit failed, see $LOGS/pairing.$c.log"
      python - "$OUT/audit/pairing.$c.json" "$c" <<'PY' || true
import json, sys
r = json.load(open(sys.argv[1], encoding="utf-8")); o = r.get("independent_build_of_b", {})
print(f"  {sys.argv[2]:8s} paired arms: {r['lines']:,} sentences, strictly paired: {r['strictly_paired']}; "
      f"the submitted diacritized arm shares {o.get('share_of_independent_tokens_also_in_paired_b', 0):.1%} "
      f"of its tokens with the paired one")
PY
    done
    # 0b. increment streams and what each rule admits
    [ -f "$BR/streams.json" ] || python scripts/rev_streams.py --news "$BUILD/news.noshakl.txt" \
      --base-corpus "$BASE_CORPUS" --base-kv "$(base_model 42).kv" --existing "$BUILD" \
      --out "$BR" | tee "$LOGS/streams.log"
    # 0c. the anchors of the stability measure are one fixed list
    [ -f "$OUT/audit/anchors.json" ] || python scripts/rev_audit.py anchors \
      --base "$(base_model 42).kv" --out "$OUT/audit/anchors.json" --models \
      $(ls "$MODELS"/lexicon.noshakl.cbow.v?.model.kv "$MODELS"/chains/*.model.kv \
           "$MODELS"/seeds/lexicon.noshakl.cbow.seed?.model.kv 2>/dev/null) \
      > "$LOGS/anchors.log" 2>&1 || echo "anchor check failed, see $LOGS/anchors.log"
    # 0d. is any test review, or a long piece of one, in the training text?
    if [ -n "$CLS" ] && [ ! -f "$OUT/audit/overlap.json" ]; then
      python scripts/rev_audit.py overlap --documents $(echo $CLS | cut -d' ' -f1) \
        --corpora $(ls "$BUILD"/{news,lexicon,mixed}.noshakl.txt 2>/dev/null) \
        --out "$OUT/audit/overlap.json" > "$LOGS/overlap.log" 2>&1 \
        || echo "overlap check failed, see $LOGS/overlap.log"
    fi
  else
    echo "paired rebuild + pairing audit for: $COMPOSITIONS; streams; anchors; overlap"
  fi
fi
[ -f "$BR/streams.json" ] || [ "$PLAN" = 1 ] || has 0 \
  || die "run stage 0 first (it writes the increment streams)"

# ========================================================================== #
if has 1; then
  say "stage 1: timings -- leave the computer alone until this stage ends"
  mkdir -p "$OUT/timing"
  for r in $(seq 1 "$TIMING_REPEATS"); do
    for rule in $RULES; do
      tag="timing.$rule.r$r"
      [ -f "$OUT/timing/$tag.json" ] && continue
      if [ "$PLAN" = 1 ]; then echo "  $tag"; continue; fi
      echo "  $(date '+%H:%M') $tag"
      python scripts/rev_chain.py --timing --tag "$tag" --base "$(base_model 42)" \
        --rule "$rule" --increments $(stream A) $UPDATE_ARGS --scratch "$MR/scratch" \
        --out "$OUT/timing/$tag.json" > "$LOGS/$tag.log" 2>&1 || echo "$tag" >> "$FAILED"
    done
    tag="timing.retrain.r$r"
    [ -f "$OUT/timing/$tag.json" ] && continue
    if [ "$PLAN" = 1 ]; then echo "  $tag"; continue; fi
    echo "  $(date '+%H:%M') $tag"
    m="$MR/scratch/$tag.model"
    if python scripts/rev_timed.py --out "$OUT/timing/$tag.json" -- \
         $(train_cmd "$UNION" "$m" cbow 42) > "$LOGS/$tag.log" 2>&1; then
      cp "$m.manifest.json" "$OUT/timing/$tag.manifest.json"
    else
      echo "$tag" >> "$FAILED"
    fi
    rm -f "$m" "$m".*
  done
fi

# ========================================================================== #
if has 2; then
  say "stage 2: chains (seeds x stream orders x rules) and schedule sweep"
  queue_new 2
  for seed in $SEEDS; do
    base=$(base_model "$seed")
    [ -e "$base" ] || { echo "  no base model for seed $seed ($base) -- skipped"; continue; }
    for order in $ORDERS; do for rule in $RULES; do
      tag="chain.cbow.s$seed.o$order.$rule"
      add "$tag" "$OUT/chains/$tag.json" "$(chain "$tag" "$base" "$rule" "$REF" \
        --reference-other-seed "$REF2.kv" --increments $(stream "$order") $UPDATE_ARGS \
        --meta "'{\"study\":\"matrix\",\"order\":\"$order\"}'" $(keep_flag "$seed" "$order" "$tag"))"
    done; done
  done
  for seed in $SWEEP_SEEDS; do
    base=$(base_model "$seed"); [ -e "$base" ] || continue
    for alpha in $SWEEP_ALPHAS; do for epochs in $SWEEP_EPOCHS; do for rule in $RULES; do
      [ "$alpha" = 0.005 ] && [ "$epochs" = 3 ] && continue     # that cell is the matrix
      tag="sweep.cbow.s$seed.a$alpha.e$epochs.$rule"
      add "$tag" "$OUT/chains/$tag.json" "$(chain "$tag" "$base" "$rule" "$REF" \
        --increments $(stream A) --epochs "$epochs" --start-alpha "$alpha" --end-alpha 0.0001 \
        --meta "'{\"study\":\"sweep\",\"order\":\"A\"}'")"
    done; done; done
  done
  run_queue "$JOBS"
fi

# ========================================================================== #
if has 3; then
  say "stage 3: controls"
  queue_new 3
  for seed in $SEEDS; do
    base=$(base_model "$seed"); [ -e "$base" ] || continue
    for k in 1 2 3; do            # an update that brings no new text
      tag="control.old.cbow.s$seed.k$k"
      add "$tag" "$OUT/chains/$tag.json" "$(chain "$tag" "$base" increment "" \
        --increments "$BR/control_base_$k.txt" $UPDATE_ARGS \
        --meta "'{\"study\":\"control_old_text\",\"third\":$k}'")"
    done
    tag="chain.cbow.s$seed.oA.replay_random"   # same extra exposure, not targeted
    add "$tag" "$OUT/chains/$tag.json" "$(chain "$tag" "$base" replay_random "$REF" \
      --increments $(stream A) $UPDATE_ARGS \
      --meta "'{\"study\":\"matrix\",\"order\":\"A\"}'" $(keep_flag "$seed" A "$tag"))"
    tag="base.cbow.s$seed"                     # the base itself: the "no update" row
    add "$tag" "$OUT/chains/$tag.json" "$(chain "$tag" "$base" increment "$REF" \
      --count-increments $(stream A) --meta "'{\"study\":\"no_update\",\"order\":\"A\"}'")"
  done
  for order in $ORDERS; do                     # a second retraining: what a chain could reach
    tag="ceiling.cbow.o$order"
    add "$tag" "$OUT/chains/$tag.json" "$(chain "$tag" "$REF2" increment "$REF" \
      --count-increments $(stream "$order") --admission-base-kv "$(base_model 42).kv" \
      --admission-base-corpus "$BASE_CORPUS" \
      --meta "'{\"study\":\"retrained_other_seed\",\"order\":\"$order\"}'")"
  done
  tag="reference.cbow.s42"
  add "$tag" "$OUT/chains/$tag.json" "$(chain "$tag" "$REF" increment "" \
    --meta "'{\"study\":\"retrained\"}'")"
  run_queue "$JOBS"
fi

# ========================================================================== #
if has 4; then
  say "stage 4: skip-gram"
  mkdir -p "$MR/sg"
  SGREF="$MR/sg/retrained.sg.seed42.model"; SGREF2="$MR/sg/retrained.sg.seed1.model"
  if [ ! -e "$(sg_base 42)" ]; then
    echo "  no skip-gram base model ($(sg_base 42)) -- stage skipped"
  else
    queue_new 4a                               # the models skip-gram needs first
    add "train.sg.ref42" "$SGREF" "$(train_cmd "$UNION" "$SGREF" sg 42)"
    add "train.sg.ref1" "$SGREF2" "$(train_cmd "$UNION" "$SGREF2" sg 1)"
    for seed in $SG_SEEDS; do
      [ "$seed" = 42 ] && continue
      add "train.sg.base$seed" "$(sg_base "$seed")" \
        "$(train_cmd "$BASE_CORPUS" "$(sg_base "$seed")" sg "$seed")"
    done
    run_queue "$JOBS"
    queue_new 4b
    for seed in $SG_SEEDS; do
      base=$(sg_base "$seed")
      for order in $SG_ORDERS; do for rule in $RULES; do
        tag="chain.sg.s$seed.o$order.$rule"
        add "$tag" "$OUT/chains/$tag.json" "$(chain "$tag" "$base" "$rule" "$SGREF" \
          --reference-other-seed "$SGREF2.kv" --increments $(stream "$order") $UPDATE_ARGS \
          --meta "'{\"study\":\"matrix\",\"order\":\"$order\"}'")"
      done; done
      tag="control.old.sg.s$seed.k1"
      add "$tag" "$OUT/chains/$tag.json" "$(chain "$tag" "$base" increment "" \
        --increments "$BR/control_base_1.txt" $UPDATE_ARGS \
        --meta "'{\"study\":\"control_old_text\",\"third\":1}'")"
      tag="base.sg.s$seed"
      add "$tag" "$OUT/chains/$tag.json" "$(chain "$tag" "$base" increment "$SGREF" \
        --count-increments $(stream A) --meta "'{\"study\":\"no_update\",\"order\":\"A\"}'")"
    done
    for order in $SG_ORDERS; do
      tag="ceiling.sg.o$order"
      add "$tag" "$OUT/chains/$tag.json" "$(chain "$tag" "$SGREF2" increment "$SGREF" \
        --count-increments $(stream "$order") --admission-base-kv "$(sg_base 42).kv" \
        --admission-base-corpus "$BASE_CORPUS" \
        --meta "'{\"study\":\"retrained_other_seed\",\"order\":\"$order\"}'")"
    done
    tag="reference.sg.s42"
    add "$tag" "$OUT/chains/$tag.json" "$(chain "$tag" "$SGREF" increment "" \
      --meta "'{\"study\":\"retrained\"}'")"
    run_queue "$JOBS"
    if [ "$PLAN" = 0 ] && [ ! -f "$OUT/sg_seed_variance.json" ]; then
      kvs=""; for seed in $SG_SEEDS; do [ -e "$(sg_base "$seed").kv" ] && kvs="$kvs $(sg_base "$seed").kv"; done
      [ "$(echo $kvs | wc -w)" -ge 2 ] && python scripts/compare_models.py --models $kvs \
        --out "$OUT/sg_seed_variance.json" > "$LOGS/sg_seed_variance.log" 2>&1
    fi
  fi
fi

# ========================================================================== #
if has 5; then
  say "stage 5: grid on paired corpora, corpus draws, balanced mixture"
  GRID="$MR/grid"; mkdir -p "$GRID"
  grid_comps=""
  for c in $COMPOSITIONS; do
    if [ -f "$BR/$c.shakl.txt.manifest.json" ]; then grid_comps="$grid_comps $c"
    else echo "  no paired corpus for '$c' (stage 0 could not build it) -- composition skipped"; fi
  done
  if [ "$PLAN" = 0 ]; then
    for c in $grid_comps; do      # the undiacritized arm is unchanged: reuse its models
      for arch in $ARCHITECTURES; do
        for f in "$MODELS/$c.noshakl.$arch.model"*; do
          [ -e "$f" ] && ln -sf "$(readlink -f "$f")" "$GRID/$(basename "$f")"
        done
      done
    done
    # extra draws and the balanced mixture need their corpora first (minutes each)
    for s in $DRAW_SEEDS; do for c in $grid_comps; do
      [ -f "$BR/draw$s/$c.shakl.txt.manifest.json" ] || python -m arabemb.paired \
        --spec "configs/corpus_$c.json" --out-prefix "$BR/draw$s/$c" \
        --token-budget "$TOKEN_BUDGET" --budget-seed "$s" > "$LOGS/paired.draw$s.$c.log" 2>&1 \
        || echo "paired.draw$s.$c" >> "$FAILED"
    done; done
    if [ "${SKIP_BALANCED:-0}" != 1 ] && [ -f configs/corpus_balanced.json ] \
       && [ ! -f "$BR/balanced.shakl.txt.manifest.json" ]; then
      python -m arabemb.paired --spec configs/corpus_balanced.json --out-prefix "$BR/balanced" \
        --token-budget "$TOKEN_BUDGET" --budget-mode weight --budget-seed 42 \
        > "$LOGS/paired.balanced.log" 2>&1 || echo "paired.balanced" >> "$FAILED"
    fi
    [ -f "$OUT/corpus_stats.json" ] || python scripts/corpus_stats.py --build "$BR" \
      --pattern "*akl.txt" --out "$OUT/corpus_stats.json" > "$LOGS/corpus_stats.log" 2>&1
  fi
  queue_new 5a; light="$QUEUE"; heavy_q="$OUT/.queue.5b"; : > "$heavy_q"
  comps_all="$grid_comps"
  [ "${SKIP_BALANCED:-0}" != 1 ] && [ -f configs/corpus_balanced.json ] && comps_all="$comps_all balanced"
  for c in $comps_all; do
    arms="shakl"; [ "$c" = balanced ] && arms="shakl noshakl"
    for arm in $arms; do for arch in $ARCHITECTURES; do
      m="$GRID/$c.$arm.$arch.model"
      case "$arch" in
        fasttext*) [ "${SKIP_FASTTEXT:-0}" = 1 ] && continue; QUEUE="$heavy_q" ;;
        *) QUEUE="$light" ;;
      esac
      add "train.grid.$c.$arm.$arch" "$m.kv" \
        "$(train_cmd "$BR/$c.$arm.txt" "$m" "$arch" 42) && $(slim "$m")"
    done; done
  done
  QUEUE="$light"
  for s in $DRAW_SEEDS; do for c in $grid_comps; do for arm in shakl noshakl; do
    m="$MR/draw$s/$c.$arm.cbow.model"
    add "train.draw$s.$c.$arm" "$m.kv" \
      "$(train_cmd "$BR/draw$s/$c.$arm.txt" "$m" cbow "$s") && $(slim "$m")"
  done; done; done
  run_queue "$JOBS"
  QUEUE="$heavy_q"; run_queue "$JOBS_HEAVY"

  if [ "$PLAN" = 0 ]; then
    # probes drawn from the words every model of the revised grid has
    mkdir -p "$EVR"
    for item in "$EVAL"/*; do
      [ "$(basename "$item")" = probes.json ] && continue
      [ -e "$EVR/$(basename "$item")" ] || ln -s "$(readlink -f "$item")" "$EVR/$(basename "$item")"
    done
    grid_kvs=$(ls "$GRID"/*.model.kv 2>/dev/null | grep -E '/(news|lexicon|mixed)\.(shakl|noshakl)\.(cbow|sg|fasttext_cbow)\.model\.kv$')
    if [ -n "$grid_kvs" ]; then
      [ -f "$EVR/probes.json" ] || python scripts/build_probes.py --models $grid_kvs \
        --out "$EVR/probes.json" > "$LOGS/probes.log" 2>&1
      python scripts/eval_all.py --models "$GRID" --eval "$EVR" --out "$OUT/eval_grid" \
        > "$LOGS/eval_grid.log" 2>&1 || echo "eval_grid" >> "$FAILED"
      python scripts/rev_grid_pass.py --models "$GRID" --eval "$EVR" --out "$OUT/grid_pass" \
        > "$LOGS/grid_pass.log" 2>&1 || echo "grid_pass" >> "$FAILED"
      python scripts/collect_finish.py --reports "$OUT/eval_grid" --eval "$EVR" \
        --out "$OUT/grid_finish" > "$LOGS/grid_finish.log" 2>&1 || true
    fi
    for s in $DRAW_SEEDS; do
      ls "$MR/draw$s"/*.model.kv > /dev/null 2>&1 || continue
      python scripts/eval_all.py --models "$MR/draw$s" --eval "$EVR" --out "$OUT/eval_draw$s" \
        > "$LOGS/eval_draw$s.log" 2>&1 || echo "eval_draw$s" >> "$FAILED"
    done
  fi
fi

# ========================================================================== #
if has 6 && [ "$PLAN" = 0 ]; then
  say "stage 6: collate"
  python scripts/rev_collect.py --revision "$OUT" --build-rev "$BR" \
    --finish reports/finish --probes "$EVR/probes.json" > "$LOGS/collect.log" 2>&1 \
    || echo "collect" >> "$FAILED"
  tail -2 "$LOGS/collect.log"
fi

rmdir "$MR/scratch" 2>/dev/null || true
rm -f "$OUT"/.queue.*
echo
if [ -s "$FAILED" ]; then
  echo "FINISHED WITH FAILURES -- these jobs did not complete (logs in $LOGS/):"
  sed 's/^/  /' "$FAILED"
  echo "Run the same command again: finished jobs are skipped, these are retried."
  exit 1
fi
rm -f "$FAILED"
[ "$PLAN" = 1 ] && echo "plan only: nothing was run." || echo "Done. Reports are in $OUT/ (start with $OUT/summary.md)."

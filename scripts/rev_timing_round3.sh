#!/usr/bin/env bash
# One timing session for every cost in the paper (round 3, comment on Table 8).
# Tables 6 and 8 get the same retraining reference and the same clock boundaries:
#   per repeat: per-increment rule, replay rule, the six schedules of Table 8
#   (cumulative rule; rate 0.005 with three epochs is the cumulative row of
#   Table 6), then one retraining on the union.
# Fixed conditions, recorded for every job in state.tsv:
#   - jobs are pinned to the performance cores (CORES), one job at a time;
#   - sleep, idle and the lid switch are blocked while the script runs;
#   - a job during which the machine slept is set aside (.suspended) and redone.
# Leave the computer alone, on mains power, while it runs.
# Rerun the same command to resume.   --plan lists the jobs.
#   REPEATS=3  ALPHAS="0.005 0.01 0.025"  EPOCHS="3 5"  CORES=0-11
set -uo pipefail
cd "$(dirname "$0")/.."
if [ -z "${REV_INHIBITED:-}" ] && [ "${1:-}" != "--plan" ] && command -v systemd-inhibit >/dev/null; then
  export REV_INHIBITED=1
  exec systemd-inhibit --what=sleep:idle:handle-lid-switch --who=rev_timing_round3 \
       --why="timing session" bash "$0" "$@"
fi
PLAN=0; [ "${1:-}" = "--plan" ] && PLAN=1
PY=${PY:-.venv/bin/python}
REPEATS=${REPEATS:-3}; ALPHAS=${ALPHAS:-"0.005 0.01 0.025"}; EPOCHS=${EPOCHS:-"3 5"}
CORES=${CORES:-$(cat /sys/devices/cpu_core/cpus 2>/dev/null || echo "")}
BUILD=build; MODELS=models; BR=build_rev; MR=models_rev
OUT=${OUT:-reports/revision/timing_r3}; LOGS=${LOGS:-logs/revision/timing_r3}
TRAIN_ARGS="--vector-size 300 --window 5 --min-count 10 --negative 10 --epochs 5 --workers 1"
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2} OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
BASE="$MODELS/lexicon.noshakl.cbow.model"
UNION=${UNION:-"$BUILD/lexicon_plus_news.noshakl.txt"}      # UNION, STREAM, OUT, LOGS: override only to test the script
STREAM=${STREAM:-"$BR/stream_interleaved_1.txt $BR/stream_interleaved_2.txt $BR/stream_interleaved_3.txt"}
PIN=""; [ -n "$CORES" ] && PIN="taskset -c $CORES"

clocks() { "$PY" -c "import time; print(time.time(), time.monotonic())"; }
state() {  # profile, mains, turbo off flag, energy preference of the first pinned core
  local c=${CORES%%[-,]*}; c=${c:-0}
  echo "$(powerprofilesctl get 2>/dev/null || echo '?') $(cat /sys/class/power_supply/A*/online 2>/dev/null | head -1) \
$(cat /sys/devices/system/cpu/intel_pstate/no_turbo 2>/dev/null || echo '?') \
$(cat /sys/devices/system/cpu/cpu$c/cpufreq/energy_performance_preference 2>/dev/null || echo '?')"
}
# run_job <tag> <command...>: runs the command, checks that the machine did not sleep
run_job() {
  local tag=$1; shift
  [ -f "$OUT/$tag.json" ] && return 0
  if [ "$PLAN" = 1 ]; then echo "  $tag"; return 0; fi
  echo "$(date '+%H:%M') $tag"
  local before after ok=1 load; before=$(clocks); load=$(cut -d' ' -f1 /proc/loadavg)
  "$@" > "$LOGS/$tag.log" 2>&1 || ok=0
  after=$(clocks)
  local slept; slept=$("$PY" -c "import sys; a=[float(x) for x in sys.argv[1:]]; print(round((a[2]-a[0])-(a[3]-a[1]),1))" $before $after)
  local rate; rate=$(grep -o "[0-9]* effective words/s" "$LOGS/$tag.log" | head -1 | cut -d' ' -f1)
  [ -z "$rate" ] && [ -f "$OUT/$tag.json" ] && rate=$("$PY" -c "
import json, sys
u = json.load(open(sys.argv[1])).get('updates', [])
t = sum(x['train_seconds'] for x in u)
n = sum(x['bookkeeping']['trained_tokens_per_epoch'] for x in u) * int(sys.argv[2])
print(round(n / t) if t else '?')" "$OUT/$tag.json" "${EP:-0}" 2>/dev/null)
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(date '+%F %T')" "$tag" "$(state)" "load=$load" "slept=$slept" "words_per_s=${rate:-?}" >> "$OUT/state.tsv"
  if [ "$ok" = 0 ]; then echo "$tag" >> "$FAILED"; rm -f "$OUT/$tag.json"; return 1; fi
  if "$PY" -c "import sys; sys.exit(0 if float(sys.argv[1]) > 2 else 1)" "$slept"; then
    echo "  machine slept ${slept}s during $tag: set aside, will be redone"
    mv "$OUT/$tag.json" "$OUT/$tag.json.suspended"; REDO=1; return 1
  fi
}
chain() {  # chain <tag> <rule> <alpha> <epochs>
  EP=$4 run_job "$1" $PIN "$PY" scripts/rev_chain.py --timing --tag "$1" --base "$BASE" --rule "$2" \
    --increments $STREAM --epochs "$4" --start-alpha "$3" --end-alpha 0.0001 \
    --scratch "$MR/scratch" --out "$OUT/$1.json"
}

FAILED="$OUT/failed_jobs.txt"
if [ "$PLAN" = 0 ]; then
  mkdir -p "$OUT" "$LOGS" "$MR/scratch"; : > "$FAILED"
  echo "cores: ${CORES:-not pinned}; state (profile, mains, no_turbo, preference): $(state); load: $(cut -d' ' -f1-3 /proc/loadavg)"
fi
for pass in 1 2; do          # second pass redoes the jobs spoiled by a sleep
  REDO=0
  for r in $(seq 1 "$REPEATS"); do
    chain "timing.increment.a0.005.e3.r$r" increment 0.005 3
    chain "timing.replay.a0.005.e3.r$r" replay 0.005 3
    for alpha in $ALPHAS; do for epochs in $EPOCHS; do
      chain "timing.cumulative.a$alpha.e$epochs.r$r" cumulative "$alpha" "$epochs"
    done; done
    tag="timing.retrain.r$r"; m="$MR/scratch/timing_r3.retrain.r$r.model"
    if [ ! -f "$OUT/$tag.json" ] && [ "$PLAN" = 0 ]; then
      run_job "$tag" $PIN "$PY" scripts/rev_timed.py --out "$OUT/$tag.json" -- \
        "$PY" -m arabemb.train --corpus "$UNION" --out "$m" --architecture cbow --seed 42 $TRAIN_ARGS \
        && cp "$m.manifest.json" "$OUT/$tag.manifest.json"
      rm -f "$m" "$m".*
    elif [ "$PLAN" = 1 ] && [ ! -f "$OUT/$tag.json" ]; then echo "  $tag"; fi
  done
  [ "$REDO" = 1 ] || break
done
[ "$PLAN" = 1 ] && exit 0
"$PY" scripts/rev_timing_round3_collect.py --dir "$OUT" || true
echo "$(date '+%H:%M') done; failed: $(wc -l < "$FAILED")"

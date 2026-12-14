#!/usr/bin/env bash
# The extra RiverText runs behind the reply to R2.1, one at a time (each needs 8 to 10 GB).
#   run B (same passes as gensim) was started by hand first:
#     rev_rivertext_trial.py --corpora <stream> --passes 5 3 3 3 --save-top 300000 --save $M/icbow.s42.oA.p5333
# Every step is skipped when its report exists.
set -u
cd "$(dirname "$0")/.."
ST="build/lexicon.noshakl.txt build_rev/stream_interleaved_1.txt build_rev/stream_interleaved_2.txt build_rev/stream_interleaved_3.txt"
R=reports/revision/rivertext; M=models_rev/rivertext; L=logs/revision
RT=.venv-rivertext/bin/python; PY=.venv/bin/python
train() {   # train <name> <args...>
  local name="$1"; shift
  [ -f "$R/$name.json" ] && return 0
  echo "$(date +%H:%M) train $name"
  $RT scripts/rev_rivertext_trial.py --seconds 1000000 --save "$M/$name" --out "$R/$name.json" "$@" \
    > "$L/rivertext.$name.log" 2>&1 || echo "FAILED $name"
}
score() {   # score <report name> <args...>
  local name="$1"; shift
  [ -f "$R/$name.json" ] && return 0
  echo "$(date +%H:%M) score $name"
  $PY scripts/rev_rivertext_eval.py --out "$R/$name.json" "$@" > "$L/rivertext.$name.log" 2>&1 || echo "FAILED $name"
}
train icbow.s1.oA          --corpora $ST --seed 1                        # run A
train icbow.s42.oA.rerun   --corpora $ST --seed 42                       # seed 42 again, with input vectors
train icbow.s1.base.p5     --corpora build/lexicon.noshakl.txt --passes 5 --seed 1 --save-top 300000   # floor for B
for sfx in "" ".in"; do
  tag=$([ -z "$sfx" ] && echo sum || echo in)
  score eval.A.s1.$tag  --prefix $M/icbow.s1.oA        --suffix "$sfx" --floor-with $M/icbow.s42.oA.rerun
  score eval.A.s42.$tag --prefix $M/icbow.s42.oA.rerun --suffix "$sfx" --floor-with $M/icbow.s1.oA
  score eval.B.s42.$tag --prefix $M/icbow.s42.oA.p5333 --suffix "$sfx" --types-from $M/icbow.s42.oA \
        --floor-with $M/icbow.s1.base.p5
done
echo "$(date +%H:%M) queue finished"

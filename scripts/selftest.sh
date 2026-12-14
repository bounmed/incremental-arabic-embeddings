#!/usr/bin/env bash
# Run the whole pipeline -- submitted study, then the revision -- on a small
# synthetic collection, in a sandbox, in a few minutes.
#
#   bash scripts/selftest.sh [sandbox folder]
#
# Nothing outside the sandbox is read or written.  The text is random, so the
# numbers mean nothing; what is tested is that every stage runs, that the
# paired corpora are paired, and that the bookkeeping agrees with the models.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
box="${1:-$(mktemp -d)}"
mkdir -p "$box/code"
app="$box/code/arabemb"
rm -rf "$app"; mkdir -p "$app"
cp -r "$here/arabemb" "$here/scripts" "$here/configs" "$app/"
find "$app" -name __pycache__ -prune -exec rm -rf {} +
cd "$app"

export TOKEN_BUDGET=${TOKEN_BUDGET:-300000} ARCHITECTURES="cbow sg" WORKERS=1
python scripts/make_synthetic.py --data "$box/code/data" --eval eval

echo; echo "#### submitted study ####"
bash scripts/run_experiments.sh > "$box/run_experiments.log" 2>&1 \
  || { tail -20 "$box/run_experiments.log"; exit 1; }
SKIP_FETCH=1 SEEDS="1" bash scripts/finish_paper.sh > "$box/finish_paper.log" 2>&1 \
  || { tail -20 "$box/finish_paper.log"; exit 1; }

echo; echo "#### revision ####"
SEEDS="42 1" ORDERS="A C" SWEEP_SEEDS="42" SWEEP_ALPHAS="0.005 0.025" SWEEP_EPOCHS="3" \
TIMING_REPEATS=1 SG_SEEDS="42 1" DRAW_SEEDS="1" KEEP_SEEDS="42" MIN_FREE_GB=1 \
  bash scripts/revision.sh

python - <<'PY'
import json
s = json.load(open("reports/revision/summary.json", encoding="utf-8"))
problems = []
for name, p in s["pairing"].items():
    if not p["audit"]["strictly_paired"]:
        problems.append(f"{name}: arms are not paired")
for row in s["chains"]["rows"]:
    if not row["vocabulary_matches_counting"]:
        problems.append(f"{row}: vocabulary differs from the counting prediction")
    if not row["anchors_fixed"]:
        problems.append(f"{row}: anchors moved")
    if row["rule"] != "increment" and row["recall"]["mean"] != 1.0:
        problems.append(f"{row['rule']}: cumulative vocabulary is not the retrained one")
if not s["chains"]["rows"]:
    problems.append("no chain reports")
if not s["timing"]["rules"]:
    problems.append("no timings")
if not s["grid"]:
    problems.append("no grid evaluation")
print("\nSELF-TEST", "FAILED:" if problems else "PASSED")
for p in problems:
    print("  -", p)
raise SystemExit(1 if problems else 0)
PY
echo "sandbox: $box"

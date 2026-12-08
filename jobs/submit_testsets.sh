#!/bin/bash
# Evaluate the trained models on every test file in a folder: one evaluation job per file, then a
# short job that compares them all (it waits for the others, and runs even if one of them failed).
#
#   CONFIG=$PWD/examples/configs/MilanDataset_LongTrain.yaml RESULTS_DIR=$HOME/results/MilanDataset_LongTrain \
#       bash jobs/submit_testsets.sh /home/jcolombini/data/Test
#
# Arguments: the folder, and optionally a file pattern (default "*.csv").
# Optional variables: MODELS=A:B (only these models), TASKS=recovery:next_location (only these tasks;
# names as in eval.tasks: recovery next_location continuous mode_classification generation
# user_identification anomaly_detection retrieval efficiency), QUEUE=q02daneel (q07daneel runs 2 jobs per user
# at a time, q02daneel 6; extra jobs simply wait), WALLTIME=24:00:00 (per evaluation job; default the
# 12 h of evaluate.pbs).
# Chosen epochs instead of the weights each training kept: FROM_SWEEP=latest (and PICK=family, or
# EPOCHS=MODEL=EPOCH:...; see jobs/evaluate.pbs). The comparison then reads only those runs and is written
# to $RESULTS_DIR/testsets_chosen/, next to the comparison of the kept weights.
# Each file must have the columns of the config's test_path. Results: one run per test set,
# $RESULTS_DIR/runs/<run_id>-test-<file name>/, and the comparison in $RESULTS_DIR/testsets/.
set -euo pipefail
TEST_DIR="${1:?usage: CONFIG=... RESULTS_DIR=... bash jobs/submit_testsets.sh TEST_DIR [PATTERN]}"
PATTERN="${2:-*.csv}"
: "${CONFIG:?set CONFIG to the training's config file}"
: "${RESULTS_DIR:?set RESULTS_DIR to the training's results folder}"
[ -d "$TEST_DIR" ] || { echo "no such folder: $TEST_DIR"; exit 1; }
TEST_DIR="$(cd "$TEST_DIR" && pwd)"
CONFIG="$(cd "$(dirname "$CONFIG")" && pwd)/$(basename "$CONFIG")"

shopt -s nullglob
files=("$TEST_DIR"/$PATTERN)
[ ${#files[@]} -gt 0 ] || { echo "no $PATTERN files in $TEST_DIR"; exit 1; }
echo "${#files[@]} test sets in $TEST_DIR"

DEPS=""
for f in "${files[@]}"; do
    case "$f" in *,*) echo "skipping $f: qsub -v cannot pass a path containing a comma"; continue;; esac
    name="$(basename "$f")"; name="${name%.*}"
    id=$(qsub -N "t_${name:0:12}" ${QUEUE:+-q "$QUEUE"} ${WALLTIME:+-l "walltime=$WALLTIME"} \
         -v "CONFIG=$CONFIG,RESULTS_DIR=$RESULTS_DIR,TEST_FILE=$f${MODELS:+,MODELS=$MODELS}${TASKS:+,TASKS=$TASKS}${FROM_SWEEP:+,FROM_SWEEP=$FROM_SWEEP}${PICK:+,PICK=$PICK}${EPOCHS:+,EPOCHS=$EPOCHS}" \
         jobs/evaluate.pbs)
    echo "  $name: $id"
    DEPS="${DEPS:+$DEPS:}$id"
done
[ -n "$DEPS" ] || { echo "nothing submitted"; exit 1; }
WEIGHTS=""
if [ -n "${FROM_SWEEP:-}" ] || [ -n "${EPOCHS:-}" ]; then WEIGHTS=chosen; fi
cid=$(qsub -W "depend=afterany:$DEPS" -v "RESULTS_DIR=$RESULTS_DIR${WEIGHTS:+,WEIGHTS=$WEIGHTS}" jobs/compare_testsets.pbs)
echo "comparison (after all of them): $cid"
echo "track with: qstat -u ${USER:-$(whoami)}   |   results: $RESULTS_DIR/testsets${WEIGHTS:+_$WEIGHTS}/report.md"

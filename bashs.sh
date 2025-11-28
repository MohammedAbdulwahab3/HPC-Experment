#!/bin/bash
set -euo pipefail

# Uncomment the next line to trace commands for debugging:
# set -x

# Run everything: sequential + parallel (2,3,4 workers) + multi-worker comparison
WORKDIR="/home/maw/Desktop/dev_3"
cd "$WORKDIR" || { echo "Cannot cd to $WORKDIR"; exit 1; }

TRAIN_CSV="data/train/train.csv"
TEST_CSV="data/test/test.csv"

EPOCHS=50
BATCH=64
LR=0.2
PIN=1
START_CORE=0

SEQ_METRICS="data/seq_metrics.csv"
PAR_METRICS_PREFIX="data/par"

WORKERS_LIST=(2 3 4)

COMPARISON_PY="powerpoint_plots.py"
RESULTS_DIR="results"
IMAGES_DIR="images"
PREDICTIONS_CSV="preds.csv"

mkdir -p "$(dirname "$SEQ_METRICS")"
mkdir -p "$RESULTS_DIR"

echo "=== Fashion MNIST training batch ==="
echo "Working directory: $(pwd)"
echo "Train: $TRAIN_CSV"
echo "Test:  $TEST_CSV"
echo ""

if [ ! -x "./fashion_mnist_instrumented" ]; then
    echo "ERROR: ./fashion_mnist_instrumented not found or not executable. Build it first." >&2
    exit 2
fi
if [ ! -f "$TRAIN_CSV" ] || [ ! -f "$TEST_CSV" ]; then
    echo "ERROR: train/test csv not found." >&2
    exit 2
fi
if [ ! -f "$COMPARISON_PY" ]; then
    echo "WARNING: $COMPARISON_PY not found in $WORKDIR. The comparison step will fail unless you put it here."
fi

# 1) Sequential run
echo "-> Running SEQUENTIAL training..."
./fashion_mnist_instrumented \
    "$TRAIN_CSV" \
    "$TEST_CSV" \
    "$EPOCHS" \
    "$BATCH" \
    "$LR" \
    sequential \
    1 \
    0 \
    "$START_CORE" \
    "$SEQ_METRICS"

echo ""
echo "Sequential metrics saved to: $SEQ_METRICS"
echo ""

# 2) Parallel runs for each worker count
PAR_FILES=()
for W in "${WORKERS_LIST[@]}"; do
    OUT="${PAR_METRICS_PREFIX}_${W}w_metrics.csv"
    echo "-> Running PARALLEL training (${W} workers) -> $OUT"
    ./fashion_mnist_instrumented \
        "$TRAIN_CSV" \
        "$TEST_CSV" \
        "$EPOCHS" \
        "$BATCH" \
        "$LR" \
        threaded \
        "$W" \
        "$PIN" \
        "$START_CORE" \
        "$OUT" \
        "$SEQ_METRICS"

    echo "Parallel (${W}) metrics saved to: $OUT"
    echo ""
    PAR_FILES+=("$OUT")
done

# 3) Run multi-worker comparison
echo "-> Running multi-worker comparison analysis..."
PAR_ARGS=""
for f in "${PAR_FILES[@]}"; do
    PAR_ARGS="$PAR_ARGS $f"
done

PAR_WORKERS_ARG=""
for W in "${WORKERS_LIST[@]}"; do
    PAR_WORKERS_ARG="$PAR_WORKERS_ARG $W"
done

python3 "$COMPARISON_PY" "$SEQ_METRICS" $PAR_ARGS --par-workers $PAR_WORKERS_ARG --images-dir "$IMAGES_DIR" --predictions-csv "$PREDICTIONS_CSV" --output "$RESULTS_DIR" || {
    echo "Comparison script failed (check $COMPARISON_PY and input CSVs)." >&2
}

echo ""
echo "=== Analysis complete ==="
echo "Results saved to: $RESULTS_DIR"
echo ""
echo "Helpful checks:"
echo "  - view detailed analysis:  less $RESULTS_DIR/detailed_analysis_multi.txt"
echo "  - list produced plots:     ls $RESULTS_DIR/*.png"

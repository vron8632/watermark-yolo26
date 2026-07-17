#!/bin/bash
set -e
cd "$(dirname "$0")"

# Check conda environment
if [ -z "$CONDA_DEFAULT_ENV" ]; then
    echo "Please activate conda first: conda activate apjf"
    exit 1
fi

echo "========================================="
echo "  Watermark-YOLO26 — MMM 2027"
echo "  Content-Adaptive DCT-QIM Watermarking"
echo "========================================="
echo ""

# Install dependencies
pip install -q ultralytics opencv-python pywavelets 2>/dev/null || true
echo "✅ Dependencies ready"
echo ""

GLOBAL_T0=$(date +%s)

# Run experiments
echo "Running experiments..."
(cd code && python run_experiments.py)

TOTAL_MIN=$((($(date +%s) - GLOBAL_T0) / 60))
echo ""
echo "✅ All done! Total time: ${TOTAL_MIN}m"
echo "   Results: results/mmm_results.json"

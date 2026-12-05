#!/usr/bin/env bash
# End-to-end check on a tiny synthetic copy of the datasets (CPU, a few minutes, no real data).
# The numbers it prints are NOT results: the synthetic fakes are trivially separable.
set -e
cd "$(dirname "$0")/.."
python tests/make_synthetic.py /tmp/synth
python -m src.index_videos --ffpp-root /tmp/synth/ffpp --celebdf-root /tmp/synth/celeb --dfdc-root /tmp/synth/dfdc --out /tmp/smoke/videos.csv
python -m src.extract_faces --videos /tmp/smoke/videos.csv --out /tmp/smoke/crops --device cpu
python -m src.build_manifest --videos /tmp/smoke/videos.csv --log /tmp/smoke/extract_log.jsonl --out /tmp/smoke/crops.csv --report /tmp/smoke/report.csv
python -m src.train --model deit_small --no-pretrained --epochs 1 --bs 8 --workers 0 --max-train-videos 12 --crops /tmp/smoke/crops.csv --out /tmp/smoke/runs/deit_small_s0
python -m src.evaluate --run /tmp/smoke/runs/deit_small_s0 --crops /tmp/smoke/crops.csv --out /tmp/smoke/results/deit_small_s0 --bs 8 --workers 0 --n-boot 50
echo "SMOKE TEST PASSED"

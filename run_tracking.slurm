#!/bin/bash
#SBATCH --job-name=polytrack_job
#SBATCH --partition=fit
#SBATCH --qos=fitq
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=23:00:00
# ^ No runtime measurement for this dataset yet — matches the time budget
# used for other single-video/batch Polytrack runs on M3 (run_yolov8.slurm).
# Adjust once you know how long this video set takes to track.
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# ── Job config — edit these for your run ────────────────────────────────────
REPO_DIR=/path/to/Polytrack-OptiPoll
CONFIG_FILE=$REPO_DIR/path/to/your_config.yaml
# ─────────────────────────────────────────────────────────────────────────

echo "=========================================="
echo "Job started on: $(date)"
echo "Job ID: $SLURM_JOB_ID"
echo "Running on node: $(hostname)"
echo "Working directory: $(pwd)"
echo "=========================================="

module load miniforge3
conda activate yolov8

echo "Python executable:"
which python

echo "Python version:"
python --version

echo "Checking GPU:"
nvidia-smi

echo "Checking YOLO/Ultralytics:"
python -c "import ultralytics; print(ultralytics.__version__)"

cd "$REPO_DIR"
# Package lives under src/ (src/polytrack/); no editable install assumed,
# so make it importable for this job the same way tests/conftest.py does.
export PYTHONPATH="$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

echo "Starting Polytrack (headless)..."
echo "python -u -m polytrack.main --config $CONFIG_FILE --skip-existing"
python -u -m polytrack.main --config "$CONFIG_FILE" --skip-existing

echo "=========================================="
echo "Job finished on: $(date)"
echo "=========================================="

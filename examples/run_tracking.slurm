#!/bin/bash
# Example SLURM job: run Polytrack headless on one GPU over every video in the
# config's directories.source.
#
#   mkdir -p logs && sbatch examples/run_tracking.slurm
#
# Edit the #SBATCH lines for your cluster (partition, QoS, time limit) and the
# settings below. Rerunning the job continues where it stopped: --skip-existing
# skips finished videos and redoes interrupted ones. To use the GPU more fully,
# add --num-workers 2 (and raise --cpus-per-task to 8).
#
#SBATCH --job-name=polytrack
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=23:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
##SBATCH --partition=YOUR_PARTITION
##SBATCH --qos=YOUR_QOS

# ── Settings ────────────────────────────────────────────────────────────────
REPO_DIR=/path/to/Polytrack                 # this repository on the cluster
CONFIG_FILE=$REPO_DIR/config/sites/my_config.yaml
CONDA_ENV=polytrack                         # environment with the dependencies
# ────────────────────────────────────────────────────────────────────────────

set -eo pipefail

echo "Job ${SLURM_JOB_ID:-local} on $(hostname), started $(date)"

if [ ! -f "$CONFIG_FILE" ]; then
    echo "Config not found: $CONFIG_FILE" >&2
    exit 1
fi

# Activate the environment (adjust to how your cluster provides Python).
module load miniforge3 2>/dev/null || true
eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV"

python --version
nvidia-smi || echo "nvidia-smi not available"

cd "$REPO_DIR"
# Make the package importable without an editable install.
export PYTHONPATH="$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

python -u -m polytrack.main --config "$CONFIG_FILE" --skip-existing

echo "Job finished $(date)"

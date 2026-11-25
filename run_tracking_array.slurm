#!/bin/bash
#SBATCH --job-name=polytrack_array
#SBATCH --partition=fit
#SBATCH --qos=fitq
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=23:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
#
# Process a list of videos as a SLURM job array. Each array task takes the next
# VIDEOS_PER_TASK lines of VIDEO_LIST and tracks them one after another (or
# WORKERS at a time on the task's GPU).
#
#   1. python tools/make_video_list.py <video folders> --out videos.txt
#        (prints the sbatch line for step 2)
#   2. mkdir -p logs
#      VIDEO_LIST=$PWD/videos.txt OUT_ROOT=/path/to/output VIDEOS_PER_TASK=30 \
#        sbatch --array=0-N%8 run_tracking_array.slurm
#
# Settings (environment variables; the defaults are below):
#   VIDEO_LIST        required: one video path per line
#   OUT_ROOT          required: results go to $OUT_ROOT/Polytrack/<video name>/
#   REPO_DIR          this repository on the cluster
#   CONFIG_FILE       the Polytrack config (its directories.source/output are overridden)
#   CONDA_ENV         environment to activate (SKIP_ENV=1 to skip module/conda)
#   VIDEOS_PER_TASK   block size per array task (default 30)
#   WORKERS           videos processed at the same time on the task's GPU (default 1).
#                     For 2, also raise --cpus-per-task to 8: each process gets
#                     CPUS/WORKERS OpenCV threads (max 4). Check the first task's
#                     run_summary.json (seconds per frame) before using it for the batch.
#   TIME_LIMIT_SECONDS  must match --time (default 23 h); no new video is started when
#                     less than MIN_SECONDS_LEFT (default 30 min) remains
#
# Provenance: submit with POLYTRACK_GIT_COMMIT=$(git rev-parse HEAD) (and optionally
# POLYTRACK_GIT_BRANCH, POLYTRACK_GIT_DIRTY=1) when the code on the cluster has no .git.
# A SIGTERM (time limit, scancel) now stops the running video cleanly: tracks found so
# far are saved, the folder is marked INTERRUPTED, and the video is redone on resume.
#
# Resume: a video is skipped when its run_summary.json exists. A folder without one
# (job killed, video unreadable) is deleted and redone, so resubmitting the same command
# finishes the batch; python tools/make_video_list.py ... --done-in $OUT_ROOT lists what is left.
# Videos that finish without a summary are appended to $OUT_ROOT/incomplete_videos.txt.

REPO_DIR=${REPO_DIR:-/path/to/Polytrack-OptiPoll}
CONFIG_FILE=${CONFIG_FILE:-$REPO_DIR/path/to/your_config.yaml}
CONDA_ENV=${CONDA_ENV:-yolov8}
PYTHON=${PYTHON:-python}
VIDEOS_PER_TASK=${VIDEOS_PER_TASK:-30}
WORKERS=${WORKERS:-1}
TIME_LIMIT_SECONDS=${TIME_LIMIT_SECONDS:-82800}
MIN_SECONDS_LEFT=${MIN_SECONDS_LEFT:-1800}
TASK_ID=${SLURM_ARRAY_TASK_ID:-0}

if [ -z "$VIDEO_LIST" ] || [ -z "$OUT_ROOT" ]; then
    echo "VIDEO_LIST and OUT_ROOT must be set (see the comments at the top of this script)." >&2
    exit 2
fi
if [ ! -f "$VIDEO_LIST" ]; then
    echo "VIDEO_LIST not found: $VIDEO_LIST" >&2
    exit 2
fi
# config/sites/ is not under version control, so a git pull does not update it:
# copy the config to the cluster yourself and check the path here.
if [ ! -f "$CONFIG_FILE" ]; then
    echo "CONFIG_FILE not found: $CONFIG_FILE" >&2
    exit 2
fi

echo "=========================================="
echo "Job started on: $(date)"
echo "Job ID: ${SLURM_JOB_ID:-local} (array task $TASK_ID)"
echo "Running on node: $(hostname)"
echo "Videos per task: $VIDEOS_PER_TASK, workers: $WORKERS, CPUs: ${SLURM_CPUS_PER_TASK:-unset}"
echo "=========================================="

if [ "${SKIP_ENV:-0}" != "1" ]; then
    command -v module >/dev/null 2>&1 && module load miniforge3
    command -v conda >/dev/null 2>&1 && conda activate "$CONDA_ENV"
fi
echo "Python: $(command -v "$PYTHON") ($("$PYTHON" --version 2>&1))"
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$PYTHON" -c "import ultralytics; print('ultralytics', ultralytics.__version__)" 2>&1 | tail -1

cd "$REPO_DIR" || exit 2
# Which code and config this task runs (each video's run_summary.json records both).
GIT="git -c safe.directory=* -C $REPO_DIR"
echo "Code: $($GIT rev-parse --short HEAD 2>/dev/null || echo 'no git information') on branch $($GIT rev-parse --abbrev-ref HEAD 2>/dev/null || echo '?')"
if [ -n "$($GIT status --porcelain --untracked-files=normal -- src/polytrack 2>/dev/null)" ]; then
    echo "WARNING: uncommitted changes under src/polytrack; run_summary.json will say git_dirty=true"
fi
# A copy of the code without a .git folder cannot tell its own commit, so every
# run_summary.json said git_commit null. Give it the commit: either from the
# submitting shell (POLYTRACK_GIT_COMMIT=$(git rev-parse HEAD) sbatch ...) or, when
# git works on the node, from the repository here. Git's own answer wins in Python.
if [ -z "${POLYTRACK_GIT_COMMIT:-}" ]; then
    POLYTRACK_GIT_COMMIT=$($GIT rev-parse HEAD 2>/dev/null || true)
    POLYTRACK_GIT_BRANCH=$($GIT rev-parse --abbrev-ref HEAD 2>/dev/null || true)
fi
export POLYTRACK_GIT_COMMIT POLYTRACK_GIT_BRANCH POLYTRACK_GIT_DIRTY
if [ -z "$POLYTRACK_GIT_COMMIT" ]; then
    echo "WARNING: no commit known; run_summary.json will say git_commit null. Submit with POLYTRACK_GIT_COMMIT=\$(git rev-parse HEAD) sbatch ..."
fi
if command -v sha256sum >/dev/null 2>&1; then
    echo "Config: $CONFIG_FILE (sha256 $(sha256sum "$CONFIG_FILE" | cut -c1-16))"
else
    echo "Config: $CONFIG_FILE"
fi
# Package lives under src/; no editable install assumed.
export PYTHONPATH="$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
# Each process gets CPUS/WORKERS OpenCV threads (polytrack/runtime.py).
export POLYTRACK_WORKERS=$WORKERS
mkdir -p "$OUT_ROOT/Polytrack"

FIRST=$(( TASK_ID * VIDEOS_PER_TASK + 1 ))
LAST=$(( FIRST + VIDEOS_PER_TASK - 1 ))
TASK_LIST=$(mktemp "${TMPDIR:-/tmp}/polytrack_task_${TASK_ID}.XXXXXX")
sed -n "${FIRST},${LAST}p" "$VIDEO_LIST" > "$TASK_LIST"
N=$(grep -c . "$TASK_LIST")
echo "Lines $FIRST-$LAST of $VIDEO_LIST: $N video(s)"
if [ "$N" -eq 0 ]; then
    echo "Nothing to do for this task."
    rm -f "$TASK_LIST"
    exit 0
fi

run_one() {
    local video=$1
    local stem dest
    stem=$(basename "${video%.*}")
    dest="$OUT_ROOT/Polytrack/$stem"
    if [ -f "$dest/run_summary.json" ]; then
        echo "[$(date +%T)] SKIP (finished): $stem"
        return 0
    fi
    if [ ! -f "$video" ]; then
        echo "[$(date +%T)] MISSING: $video" | tee -a "$OUT_ROOT/incomplete_videos.txt"
        return 0
    fi
    echo "[$(date +%T)] START: $video"
    # --override-output deletes a half-written folder from an earlier attempt.
    "$PYTHON" -u -m polytrack.main --config "$CONFIG_FILE" --input-dir "$video" \
        --output-dir "$OUT_ROOT" --override-output
    if [ -f "$dest/run_summary.json" ]; then
        echo "[$(date +%T)] DONE: $stem"
    else
        echo "[$(date +%T)] INCOMPLETE (no run_summary.json): $stem"
        echo "$video" >> "$OUT_ROOT/incomplete_videos.txt"
    fi
}

# Worker W takes every WORKERS-th video of this task's block.
run_worker() {
    local w=$1 i=0 video
    while IFS= read -r video; do
        if [ $(( i % WORKERS )) -eq "$w" ] && [ -n "$video" ]; then
            if [ $(( SECONDS + MIN_SECONDS_LEFT )) -gt "$TIME_LIMIT_SECONDS" ]; then
                echo "[$(date +%T)] Not enough time left for another video; stopping. Resubmit to finish."
                return 0
            fi
            run_one "$video"
        fi
        i=$(( i + 1 ))
    done < "$TASK_LIST"
}

if [ "$WORKERS" -le 1 ]; then
    run_worker 0
else
    pids=""
    w=0
    while [ "$w" -lt "$WORKERS" ]; do
        run_worker "$w" &
        pids="$pids $!"
        w=$(( w + 1 ))
    done
    for pid in $pids; do wait "$pid"; done
fi

rm -f "$TASK_LIST"
echo "=========================================="
echo "Job finished on: $(date)"
echo "=========================================="

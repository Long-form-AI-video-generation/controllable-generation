#!/usr/bin/env bash
# Run with the project's Python environment active. Paths are relative to the caller.
set -euo pipefail

usage() {
    cat <<'HELP'
Usage: bash src/pose_models/train.sh BATCH FILTERED MODEL_DIR [RUN_DIR]

  BATCH       Extraction directory containing batch.json
  FILTERED    Matching pose replay from scripts.pose.filter_predictions
  MODEL_DIR   WAN 2.2 TI2V-5B checkpoint directory
  RUN_DIR     Persistent outputs (default: artifacts/pose-training in the repo)

Set POSE_BATCH, POSE_FILTERED, WAN_MODEL_DIR and optionally POSE_RUN_DIR
instead of passing paths. Override training defaults with environment variables:
  STEPS=220  SAVE_EVERY=25  LEARNING_RATE=1e-4  SEED=41  DEVICE=cuda:0

The launcher caches GPU-encoded training captions in RUN_DIR/captions before
loading WAN. Rerun with the same inputs and directory to resume training.
Choose a fresh directory for a new experiment. Closing the log view leaves
training running while the server stays up.
HELP
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
if (( $# != 0 && $# != 3 && $# != 4 )); then usage >&2; exit 2; fi
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
batch=${1:-${POSE_BATCH:-}}
filtered=${2:-${POSE_FILTERED:-}}
model=${3:-${WAN_MODEL_DIR:-}}
run=${4:-${POSE_RUN_DIR:-$repo/artifacts/pose-training}}
if [[ -z $batch || -z $filtered || -z $model ]]; then usage >&2; exit 2; fi

for file in "$batch/batch.json" "$filtered/manifest.json" "$model/config.json" \
            "$model/diffusion_pytorch_model.safetensors.index.json"; do
    [[ -f $file ]] || { echo "Missing input: $file" >&2; exit 1; }
done
batch=$(realpath -- "$batch")
filtered=$(realpath -- "$filtered")
model=$(realpath -- "$model")
mkdir -p -- "$run/checkpoints"
run=$(realpath -- "$run")
cd "$repo"

exec 9>"$run/.launcher.lock"
flock -n 9 || { echo "Run already active: $run" >&2; exit 1; }
output="$run/pose_adapter.pt"
if [[ -e $output || -L $output ]]; then
    echo "Adapter already exists: $output. Choose a new run directory." >&2
    exit 1
fi

# Only consider published step files. The trainer validates the checkpoint and inputs.
resume=()
for file in "$run/checkpoints"/step-[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9].pt; do
    if [[ -f $file ]]; then resume=(--resume "$file"); fi
done
attempt=$(mktemp -d "$run/attempt.XXXXXX")
log="$attempt/training.log"
: > "$log"

# Sample outside Python so the last measurements survive a trainer crash.
monitor() {
    while kill -0 "$1" 2>/dev/null; do
        date -u +%FT%TZ
        ps -p "$1" -o pid,pcpu,rss || true  # RSS in KiB
        if command -v nvidia-smi >/dev/null; then
            timeout 3 nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu \
                --format=csv || true
        fi
        sleep 5
    done
}

(
    trap '' HUP
    echo "Run directory: $run"
    if (( ${#resume[@]} )); then echo "Resuming from ${resume[1]}"; fi
    python -u -m src.pose_models.train \
        --batch "$batch" --filtered "$filtered" --model-dir "$model" \
        --steps "${STEPS:-220}" --save-every "${SAVE_EVERY:-25}" \
        --learning-rate "${LEARNING_RATE:-1e-4}" --seed "${SEED:-41}" \
        --device "${DEVICE:-cuda:0}" --checkpoint-dir "$run/checkpoints" \
        --caption-cache "$run/captions" \
        --output "$attempt/pose_adapter.pt" "${resume[@]}" &
    trainer=$!
    echo "Trainer PID: $trainer"
    monitor "$trainer" 9>&- >"$attempt/usage.log" 2>&1 &
    sampler=$!
    status=0
    wait "$trainer" || status=$?
    kill "$sampler" 2>/dev/null || true
    echo "Trainer exit status: $status"
    if (( status )); then exit "$status"; fi

    # Publish only after train.py saves and successfully reloads the adapter.
    test -s "$attempt/pose_adapter.pt"
    mv -- "$attempt/pose_adapter.pt" "$output"
    echo "Saved adapter: $output"
) </dev/null >>"$log" 2>&1 &
job=$!
echo "Logs: $attempt"
echo "Ctrl+C closes the log view only. To reconnect: tail -f '$log'"
tail --pid="$job" -n +1 -f "$log"
wait "$job"

#!/bin/bash
# Runs the X1 scale steps (scripts/remote_job.py lightning ...) inside a Lightning AI Studio, one after another, for
# when the Studio cannot take commands from outside. Install it once from the Studio's own terminal:
#
#     bash /teamspace/uploads/nextplay/lightning_chain.sh install
#
# It then runs at every Studio start (.lightning_studio/on_start.sh) and carries on where it stopped: finished steps
# are skipped. A free Studio stops after 4 hours, so a step only starts if it fits in what is left of the session;
# the computer that starts the Studio again reads nextplay/status and nextplay/chain.log to know what happened.
#
# Inputs come from the teamspace Drive (uploads/nextplay): code.tar.gz (src/ at one commit), commit.txt, steps.txt
# (one line per step: name, hours it needs, hours it may run, module arguments with @IN@ and @OUT@ for the input and
# work folders) and inputs/ (data tables, baseline ranks). Big intermediates (item vectors, weights) stay in this
# Studio, in nextplay/work; the small results (json, rank files) go to nextplay/results, which the keeper downloads.
set -u
SRC=/teamspace/uploads/nextplay
STUDIO=/teamspace/studios/this_studio
HERE=$STUDIO/nextplay
SESSION_HOURS=4
PKGS="polars orjson numpy scipy torch transformers faiss-cpu huggingface_hub"

if [ "${1:-}" = install ]; then
    mkdir -p "$HERE" "$STUDIO/.lightning_studio"
    cp "$SRC/lightning_chain.sh" "$HERE/chain.sh"
    hook=$STUDIO/.lightning_studio/on_start.sh
    grep -qs "nextplay/chain.sh" "$hook" || echo "nohup bash $HERE/chain.sh > /dev/null 2>&1 &" >> "$hook"
    nohup bash "$HERE/chain.sh" > /dev/null 2>&1 &
    echo "nextplay chain started; it writes its progress to $HERE/chain.log"
    exit 0
fi

if [ -s "$SRC/lightning_chain.sh" ] && ! cmp -s "$SRC/lightning_chain.sh" "$HERE/chain.sh"; then
    cp "$SRC/lightning_chain.sh" "$HERE/chain.sh" && exec bash "$HERE/chain.sh"
fi
mkdir -p "$HERE/work" "$HERE/results"
exec >> "$HERE/chain.log" 2>&1
start=$(( $(date +%s) - $(cut -d. -f1 /proc/uptime) ))  # the session began when this machine booted
log() { echo "$(date '+%a %b %d %H:%M') $*"; }
status() { echo "$*" > "$HERE/status"; }

if pgrep -f "nextplay.scale" > /dev/null; then log "a step is already running"; exit 0; fi
if ! nvidia-smi > /dev/null 2>&1; then log "no GPU on this machine: nothing started"; status "no-gpu"; exit 0; fi
log "session started on $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"

PY=$HERE/venv/bin/python
if [ ! -x "$PY" ]; then  # Python 3.12 and the pinned packages of uv.lock, as the Kaggle jobs
    log "installing the environment"
    python -m pip install -q uv && python -m uv venv -q --python 3.12 "$HERE/venv" \
        && python -m uv pip install -q --python "$PY" $(cat "$SRC/requirements.txt") \
        || { log "environment install FAILED"; status "failed install"; rm -rf "$HERE/venv"; exit 0; }
fi
rm -rf "$HERE/code" && mkdir -p "$HERE/code" && tar -xzf "$SRC/code.tar.gz" -C "$HERE/code"
COMMIT=$(cat "$SRC/commit.txt")
[ -d "$HERE/inputs" ] || { cp -r "$SRC/inputs" "$HERE/inputs.tmp" && mv "$HERE/inputs.tmp" "$HERE/inputs"; }

while IFS=$'\t' read -r step need max args; do
    [ -f "$HERE/work/done-$step" ] && continue
    hours=$("$PY" -c "print(round(($start + $SESSION_HOURS * 3600 - $(date +%s) - 900) / 3600, 2))")
    if ! "$PY" -c "import sys; sys.exit($hours < $need)"; then
        log "$step needs $need h, this session has $hours h left: waiting for the next one"
        status "waiting $step"
        exit 0
    fi
    limit=$("$PY" -c "print(min($max, $hours))")
    args=${args//@IN@/$HERE/inputs}
    args=${args//@OUT@/$HERE/work}
    log "$step started with $limit h"
    status "running $step"
    began=$(date +%s)
    (cd "$HERE" && PYTHONPATH=$HERE/code/src NEXTPLAY_COMMIT=$COMMIT OPENBLAS_NUM_THREADS=1 \
        timeout "${limit}h" "$PY" -u -m $args > "work/run-$step.log" 2>&1)
    code=$?
    seconds=$(( $(date +%s) - began ))
    cp "$HERE"/work/*.json "$HERE"/work/ranks_*.parquet "$HERE/results/" 2>/dev/null
    gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
    python -m uv pip freeze --python "$PY" 2>/dev/null | grep -iE '^(torch|transformers|numpy|polars|faiss-cpu|scipy)==' \
        > "$HERE/results/versions-$step.txt"
    echo "{\"step\": \"$step\", \"exit\": $code, \"seconds\": $seconds, \"started\": $began, \"gpu\": \"$gpu\", \"args\": \"$args\"}" \
        > "$HERE/results/run-$step.json"
    tail -c 4000 "$HERE/work/run-$step.log" > "$HERE/results/tail-$step.log"
    if [ $code -ne 0 ]; then log "$step FAILED (exit $code)"; status "failed $step"; exit 0; fi
    touch "$HERE/work/done-$step"
    log "$step done after $seconds s"
done < "$SRC/steps.txt"
status "finished"
log "chain finished"

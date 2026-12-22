#!/bin/bash
# One cell of Table 1: starts a vLLM server for the arm, runs the benchmark once (one request at a time, T = 1) and
# writes $RESULTS/<row>_<bench>_<arm>_r<run>.json.
# usage: bash run.sh <row> <arm> <bench> [run]
#   row    qwen3.8-27b | nemotron-3.5-120b
#   arm    ar | baseline | dice
#   bench  specbench | speedbench
#   run    1 | 2 | 3 (default 1), the seed of the run
set -uo pipefail
source "$(dirname "$0")/env.sh"
ROW=${1:?usage: bash run.sh <row> <arm> <bench> [run]}; ARM=${2:?arm}; BENCH=${3:?bench}; RUN=${4:-1}
[[ -f $HERE/configs/$ROW.sh ]] || { echo "unknown row $ROW" >&2; exit 2; }
case $ARM in ar|baseline|dice) ;; *) echo "unknown arm $ARM" >&2; exit 2 ;; esac
source "$HERE/configs/$ROW.sh"
case $BENCH in
  specbench)  PROMPTS=$DATA/spec_bench.jsonl;  CLIENT_ARGS="--first-turn-only --max-new-tokens 1024" ;;
  speedbench) PROMPTS=$DATA/speed_bench.jsonl; CLIENT_ARGS="--max-new-tokens 4096" ;;
  *) echo "unknown benchmark $BENCH" >&2; exit 2 ;;
esac
MODEL=$BUILD/models/$(basename "$TARGET_REPO")
DRAFT=$BUILD/models/$(basename "$DRAFT_REPO")
TAG=${ROW}_${BENCH}_${ARM}_r$RUN
SLOG=$RESULTS/logs/$TAG.server.log
CLOG=$RESULTS/logs/$TAG.client.log
mkdir -p "$RESULTS/logs"

source "$CONDA_SH"
conda activate "$DICE_ENV"
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 VLLM_USE_V2_MODEL_RUNNER=1

SERVER_ENV=(PYTHONPATH="$BUILD/EAGLE-4" CUDA_VISIBLE_DEVICES="$GPUS")
# shellcheck disable=SC2206
SERVER_ARGS=(--tensor-parallel-size 4 --dtype bfloat16 --trust-remote-code --seed 721 --host 127.0.0.1 --port "$PORT"
             --max-model-len 32768 --gpu-memory-utilization 0.85 --max-num-seqs 32 --no-enable-prefix-caching
             --generation-config vllm --linear-backend flashinfer_cutedsl $SERVER_FLAGS)
case $ARM in
  ar) ;;
  baseline|dice)
    SPEC="{\"method\":\"eagle_harness\",\"model\":\"$DRAFT\",\"method_config\":{\"mode\":\"static\",\"node_top_k\":$TREE_TOP_K,\"tree_depth\":$TREE_DEPTH,\"max_verify_width\":$TREE_WIDTH${COST_TABLES:+,\"data_path\":\"$HERE/$COST_TABLES\"}}}"
    SERVER_ARGS+=(--attention-backend CUSTOM --speculative-config "$SPEC")
    # shellcheck disable=SC2206
    [[ -n $DRAFT_ENV ]] && SERVER_ENV+=($DRAFT_ENV)
    [[ $ARM == dice ]] && SERVER_ENV+=(EH_DICE="$DICE") ;;
esac
[[ -n $CUDAGRAPH_MAX ]] && SERVER_ARGS+=(--compilation-config "{\"max_cudagraph_capture_size\": $CUDAGRAPH_MAX}")

PID=
start_server() {
  local t0; t0=$(date +%s)
  rm -f "$SLOG"
  env "${SERVER_ENV[@]}" setsid vllm serve "$MODEL" "${SERVER_ARGS[@]}" > "$SLOG" 2>&1 &
  PID=$!
  until grep -q "Application startup complete" "$SLOG" 2>/dev/null; do
    if ! kill -0 "$PID" 2>/dev/null; then echo "[$TAG] server died during startup"; tail -25 "$SLOG"; return 1; fi
    if (( $(date +%s) - t0 > ${READY_TIMEOUT:-2400} )); then echo "[$TAG] server not ready"; tail -25 "$SLOG"; return 1; fi
    sleep 5
  done
  echo "[$TAG] server ready after $(( $(date +%s) - t0 )) s"
}
stop_server() {
  [[ -n $PID ]] || return 0
  kill -TERM -- -"$PID" 2>/dev/null
  for _ in $(seq 1 24); do kill -0 "$PID" 2>/dev/null || break; sleep 5; done
  kill -KILL -- -"$PID" 2>/dev/null
  PID=
  sleep 10
}
trap stop_server EXIT

echo "[$TAG] vllm serve $MODEL ${SERVER_ARGS[*]}"
start_server || exit 1
if grep -q "saved AOT compiled function" "$SLOG"; then
  # a start that compiled the model's graphs is followed by one that loads them
  stop_server
  mv "$SLOG" "$SLOG.first"
  start_server || exit 1
fi
# shellcheck disable=SC2086
python "$HERE/client.py" --port "$PORT" --data "$PROMPTS" --tokenizer "$MODEL" --seed "$RUN" $CLIENT_ARGS \
  --out "$RESULTS/$TAG.json" > "$CLOG" 2>&1
rc=$?
tail -1 "$CLOG" | cut -c1-600
echo "[$TAG] finished rc=$rc"
exit $rc

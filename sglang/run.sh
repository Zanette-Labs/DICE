#!/bin/bash
# One cell of Table 1: start a server for one arm, run the benchmark client, stop the server.
# usage: bash run.sh <row> <arm> <bench> [run]
#   row    qwen3.8-mtp | qwen3.6-mtp | mimo-mtp | qwen3.8-eagle4 | nemotron-eagle4
#   arm    ar | baseline | dice
#   bench  specbench | speedbench
#   run    1 | 2 | 3 (default 1): the base of the request seeds
# env: GPUS (default 0,1,2,3), PORT (default 30000), OUT (default results)
# Output: $OUT/<row>_<bench>_<arm>_r<run>.json; a finished cell is skipped.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
source "$DICE_SGLANG/rows.sh"
[[ $# -ge 3 ]] || { sed -n 2,9p "${BASH_SOURCE[0]}"; exit 1; }
row=$1 arm=$2 bench=$3 run=${4:-1}
row_config "$row" "$bench" || exit 1
OUT=${OUT:-$DICE_SGLANG/results}
PORT=${PORT:-30000}
READY_TIMEOUT=${READY_TIMEOUT:-2400}
tag=${row}_${bench}_${arm}_r${run}
[[ -f $OUT/$tag.json ]] && { echo "[$tag] done"; exit 0; }
mkdir -p "$OUT/logs" "$OUT/turns"

source "$CONDA_SH"
conda activate "$DICE_ENV"
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export CUDA_HOME=$DICE_CUDA_HOME PATH=$DICE_CUDA_HOME/bin:$PATH
export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 SGLANG_TIMEOUT_KEEP_ALIVE=3600

MODEL=$DICE_MODELS/$TARGET
[[ -f $MODEL/config.json ]] || { echo "no checkpoint at $MODEL (bash setup.sh models)" >&2; exit 1; }
[[ -f $DATA ]] || { echo "no benchmark file $DATA (bash setup.sh data)" >&2; exit 1; }
gpus=$(cut -d, -f1-"$TP" <<< "$GPUS")

tree_flags() {  # <steps-children-verified tokens>
  local s k n; IFS=- read -r s k n <<< "$1"
  echo "--speculative-num-steps $s --speculative-eagle-topk $k --speculative-num-draft-tokens $n"
}

server_env=() spec_flags="" config=""
if [[ -z $DRAFT ]]; then  # MTP module on SGLang's native worker
  mtp_env=(DICE_MTP=1 DICE_A="$DICE_A" DICE_B="$DICE_B" PYTHONPATH="$DICE_SGLANG/mtp/site")
  case $arm in
    ar)       server_env=(DICE_MTP=1 PYTHONPATH="$DICE_SGLANG/mtp/site") ;;
    baseline) spec_flags="--speculative-algorithm EAGLE $(tree_flags "$BASELINE_TREE")"
              [[ $BASELINE_RS == 1 ]] && spec_flags+=" --speculative-use-rejection-sampling" ;;
    dice)     spec_flags="--speculative-algorithm EAGLE $(tree_flags "$DICE_TREE")"
              server_env=("${mtp_env[@]}") ;;
    *) echo "arm must be ar, baseline or dice" >&2; exit 1 ;;
  esac
else                      # EAGLE-4 drafter on the EAGLE-4 worker, serve mode
  [[ -f $DICE_MODELS/$DRAFT/config.json ]] || { echo "no checkpoint at $DICE_MODELS/$DRAFT (bash setup.sh models)" >&2; exit 1; }
  eagle_flags="--speculative-algorithm EAGLE_HARNESS --speculative-draft-model-path $DICE_MODELS/$DRAFT --speculative-draft-model-quantization unquant --speculative-draft-attention-backend flashinfer --speculative-attention-mode prefill"
  case $arm in
    ar) ;;
    baseline|dice)
      if [[ $arm == dice ]]; then
        tree=$DICE_TREE costs=$DICE_COSTS
        [[ -d $DICE_THIRD_PARTY/eagle4-dice/eagle_harness ]] || { echo "no patched EAGLE-4 (bash setup.sh code)" >&2; exit 1; }
        native_lib=$(python -c "import eagle_harness, os; print(os.path.dirname(eagle_harness.__file__))")/kernels/_native/cu13/libeagle_harness_candidate.so
        server_env=(EAGLE_DICE="$EAGLE_DICE" PYTHONPATH="$DICE_THIRD_PARTY/eagle4-dice" EAGLE_HARNESS_NATIVE_LIB="$native_lib")
      else
        tree=$BASELINE_TREE costs=$BASELINE_COSTS
      fi
      spec_flags="$eagle_flags $(tree_flags "$tree")"
      rm -rf "$OUT/costs/$tag"; mkdir -p "$OUT/costs"
      cp -r "$DICE_SGLANG/eagle4/cost_tables/$costs" "$OUT/costs/$tag" || exit 1
      config="{\"mode\":\"serve\",\"cost_cache\":\"$OUT/costs/$tag\"}" ;;
    *) echo "arm must be ar, baseline or dice" >&2; exit 1 ;;
  esac
fi

slog=$OUT/logs/$tag.server.log clog=$OUT/logs/$tag.client.log
rm -f "$slog"
t0=$(date +%s)
echo "[$tag] start server on GPUs $gpus port $PORT"
# shellcheck disable=SC2086
env ${server_env[@]+"${server_env[@]}"} CUDA_VISIBLE_DEVICES=$gpus setsid sglang serve --model-path "$MODEL" --tp-size "$TP" --dtype bfloat16 --trust-remote-code \
  --attention-backend flashinfer --page-size 1 --chunked-prefill-size 16384 --disable-radix-cache \
  --random-seed 721 --skip-server-warmup --watchdog-timeout 3600 --host 127.0.0.1 --port "$PORT" \
  --mamba-ssm-dtype bfloat16 --cuda-graph-bs-decode 1 --max-running-requests 1 --cuda-graph-max-bs-decode 1 \
  --mem-fraction-static 0.70 --context-length 32768 $spec_flags \
  ${config:+--speculative-algorithm-config "$config"} > "$slog" 2>&1 &
pid=$!
stop_server() {
  kill -TERM -- -$pid 2>/dev/null
  for _ in $(seq 1 24); do kill -0 $pid 2>/dev/null || break; sleep 5; done
  kill -KILL -- -$pid 2>/dev/null
}
trap stop_server EXIT
until grep -q "fired up and ready to roll" "$slog" 2>/dev/null; do
  if ! kill -0 $pid 2>/dev/null; then echo "[$tag] server died during startup"; tail -25 "$slog"; exit 1; fi
  if (( $(date +%s) - t0 > READY_TIMEOUT )); then echo "[$tag] server not ready after $READY_TIMEOUT s"; tail -25 "$slog"; exit 1; fi
  sleep 5
done
echo "[$tag] ready after $(( $(date +%s) - t0 )) s"

rc=0
# shellcheck disable=SC2086
python "$DICE_SGLANG/bench_client.py" --port "$PORT" --data "$DATA" --tokenizer "$MODEL" --temperature 1.0 --warm 22 \
  --seed-base "$run" $CLIENT_ARGS --out "$OUT/$tag.json" --save-turns "$OUT/turns/$tag.turns.jsonl" > "$clog" 2>&1 || rc=$?
tail -1 "$clog" | cut -c1-600
echo "[$tag] finished rc=$rc after $(( $(date +%s) - t0 )) s"
exit $rc

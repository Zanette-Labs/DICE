# The five SGLang rows of Table 1. A tree is written steps-children-verified tokens.
# row_config <row> <bench> sets:
#   TARGET, DRAFT    checkpoint directories under $DICE_MODELS (DRAFT empty: the target's own MTP module)
#   TP               GPUs of the server
#   BASELINE_TREE    tree of the baseline; BASELINE_RS=1: with SGLang's rejection sampling
#   DICE_TREE        tree of DICE
#   MTP rows:        DICE_A, DICE_B   child score log_softmax(a log q + b T g), a = alpha / sigma, b = 1 / sigma
#   EAGLE-4 rows:    EAGLE_DICE       b = 1 / alpha, s = sigma / alpha
#                    BASELINE_COSTS, DICE_COSTS   cost tables under eagle4/cost_tables

row_config() {
  local row=$1 bench=$2
  DRAFT="" BASELINE_RS=0 DICE_A=1 DICE_B=1 EAGLE_DICE="" BASELINE_COSTS="" DICE_COSTS=""
  case $row in
    qwen3.8-mtp)      # alpha = 1, sigma = 1
      TARGET=Qwen3.8-27B TP=4
      BASELINE_TREE=5-1-6 BASELINE_RS=1
      DICE_TREE=5-4-16 DICE_A=1 DICE_B=1 ;;
    qwen3.6-mtp)      # alpha = 1.478, sigma = 1.449
      TARGET=Qwen3.6-35B-A3B TP=4
      BASELINE_TREE=5-1-6 BASELINE_RS=1
      DICE_TREE=5-4-12 DICE_A=1.02 DICE_B=0.69 ;;
    mimo-mtp)         # alpha = 2.684, sigma = 2.632
      TARGET=FastMTP TP=1
      if [[ $bench == specbench ]]; then BASELINE_TREE=5-4-16; else BASELINE_TREE=4-4-12; fi
      DICE_TREE=5-4-16 DICE_A=1.02 DICE_B=0.38 ;;
    qwen3.8-eagle4)   # alpha = 1.119, sigma = 1.302
      TARGET=Qwen3.8-27B DRAFT=Qwen3.8-27B-EAGLE4 TP=4
      BASELINE_TREE=12-4-16 DICE_TREE=12-4-16
      EAGLE_DICE="b=0.894,s=1.164"
      BASELINE_COSTS=qwen3.8-eagle4 DICE_COSTS=qwen3.8-eagle4 ;;
    nemotron-eagle4)  # alpha = 1.442, sigma = 1.957
      TARGET=NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16 DRAFT=Nemotron-3.5-Super-VL-120B-A12B-EAGLE4 TP=4
      BASELINE_TREE=12-4-16 DICE_TREE=12-4-16
      EAGLE_DICE="b=0.694,s=1.357"
      BASELINE_COSTS=nemotron-eagle4-baseline DICE_COSTS=nemotron-eagle4-dice
      export SGLANG_FLASHINFER_AUTOTUNE_CACHE=0 ;;
    *) echo "row must be qwen3.8-mtp, qwen3.6-mtp, mimo-mtp, qwen3.8-eagle4 or nemotron-eagle4" >&2; return 1 ;;
  esac
  case $bench in
    specbench)  DATA=$DICE_DATA/spec_bench.jsonl;  CLIENT_ARGS="--first-turn-only --max-new-tokens 1024" ;;
    speedbench) DATA=$DICE_DATA/speed_bench.jsonl; CLIENT_ARGS="--max-new-tokens 4096" ;;
    *) echo "bench must be specbench or speedbench" >&2; return 1 ;;
  esac
}

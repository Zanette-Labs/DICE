#!/bin/bash
# usage: bash setup.sh [step ...]      steps (default: env code models), then data:
#   env     conda environment with the EAGLE-4 0.1.4 wheels for vLLM
#   code    eagle-hq/EAGLE-4 at release 0.1.4 with the DICE patch and files, in $BUILD/EAGLE-4
#   models  the four checkpoints at their revisions, linked by name in $BUILD/models
#   data    bash setup.sh data <SPEED-Bench qualitative parquet>: the prompts of both benchmarks in $DATA
set -euo pipefail
source "$(dirname "$0")/env.sh"
source "$CONDA_SH"

step_env() {
  conda env list | grep -q "^$DICE_ENV " || conda create -y -n "$DICE_ENV" python=3.12
  conda activate "$DICE_ENV"
  # shellcheck disable=SC2086
  pip install "eagle-harness[vllm]==$EAGLE_HARNESS_VERSION" "vllm==$VLLM_VERSION" $WHEELS
  pip install aiohttp "huggingface_hub[cli]" pyarrow
  conda deactivate
}

step_code() {
  local src=$BUILD/EAGLE-4 wheel
  mkdir -p "$BUILD"
  [[ -d $src/.git ]] || git clone -q "$EAGLE4_REPO" "$src"
  git -C "$src" checkout -q -f "$EAGLE4_COMMIT"
  git -C "$src" clean -qfdx eagle_harness
  git -C "$src" apply "$HERE/patches/eagle4-v0.1.4.patch"
  cp -r "$HERE/harness/eagle_harness/." "$src/eagle_harness/"
  # the prebuilt native kernels of the installed wheel
  conda activate "$DICE_ENV"
  wheel=$(cd / && python -c "import eagle_harness, os; print(os.path.dirname(eagle_harness.__file__))")
  cp -r "$wheel/kernels/_native" "$src/eagle_harness/kernels/"
  conda deactivate
  echo "EAGLE-4 $(git -C "$src" log --oneline -1) + DICE: $src"
}

step_models() {
  local row repo rev path
  conda activate "$DICE_ENV"
  mkdir -p "$BUILD/models"
  for row in qwen3.8-27b nemotron-3.5-120b; do
    source "$HERE/configs/$row.sh"
    while read -r repo rev; do
      path=$(python -c "import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1], revision=sys.argv[2]))" "$repo" "$rev")
      ln -sfn "$path" "$BUILD/models/$(basename "$repo")"
      echo "$repo@$rev -> $BUILD/models/$(basename "$repo")"
    done <<< "$TARGET_REPO $TARGET_REV"$'\n'"$DRAFT_REPO $DRAFT_REV"
  done
  conda deactivate
}

step_data() {
  conda activate "$DICE_ENV"
  python "$HERE/prep_data.py" "${1:?usage: bash setup.sh data <SPEED-Bench qualitative parquet>}" --out "$DATA"
  conda deactivate
}

if [[ ${1:-} == data ]]; then step_data "${2:-}"; exit 0; fi
for s in ${*:-env code models}; do echo "######## setup: $s"; "step_$s"; done

#!/bin/bash
# One-time setup of the SGLang rows.
# usage: bash setup.sh [step ...]      steps (default: all, in this order):
#   env     conda environment with EAGLE-4 0.1.4 and its SGLang build
#   code    eagle-hq/EAGLE-4 at release 0.1.4 with eagle4/dice-eagle4.patch applied
#   cuda    CUDA 13.0.3 toolkit for the kernels compiled at server start
#   models  the six checkpoints, one directory each under $DICE_MODELS
#   data    Spec-Bench and the SPEED-Bench subset under $DICE_DATA (own conda environment)
#   check   import the stack
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
STEPS=${*:-env code cuda models data check}
[[ -f "$CONDA_SH" ]] || { echo "conda not found at $CONDA_SH (set CONDA_SH)"; exit 1; }
source "$CONDA_SH"
mkdir -p "$DICE_THIRD_PARTY"

step_env() {
  if ! conda env list | grep -q "^$DICE_ENV "; then conda create -y -n "$DICE_ENV" python=3.12; fi
  conda activate "$DICE_ENV"
  pip install "eagle-harness[sglang]==$EAGLE_HARNESS_VERSION" "sglang==$SGLANG_VERSION" \
    --extra-index-url https://eagle-hq.github.io/EAGLE-4/whl/cu130/ --extra-index-url https://download.pytorch.org/whl/cu130 \
    --extra-index-url https://pypi.nvidia.com
  pip install aiohttp "huggingface_hub[cli]"
  conda deactivate
}

step_code() {
  local src=$DICE_THIRD_PARTY/EAGLE-4
  if [[ ! -d $src/.git ]]; then git clone "$EAGLE4_REPO" "$src"; fi
  git -C "$src" checkout -q "$EAGLE4_COMMIT"
  if git -C "$src" apply --reverse --check "$DICE_SGLANG/eagle4/dice-eagle4.patch" 2>/dev/null; then
    echo "dice-eagle4.patch is applied"
  else
    git -C "$src" apply "$DICE_SGLANG/eagle4/dice-eagle4.patch"
  fi
  # the patched package alone on the path of the DICE server
  mkdir -p "$DICE_THIRD_PARTY/eagle4-dice"
  ln -sfn ../EAGLE-4/eagle_harness "$DICE_THIRD_PARTY/eagle4-dice/eagle_harness"
  echo "EAGLE-4 $(git -C "$src" log --oneline -1), $(git -C "$src" status --short | wc -l) files changed by the patch"
}

step_cuda() {
  [[ -d $DICE_THIRD_PARTY/EAGLE-4 ]] || step_code
  conda activate "$DICE_ENV"
  python "$DICE_THIRD_PARTY/EAGLE-4/tools/cuda_redist.py" "$CUDA_RELEASE" "$DICE_CUDA_HOME"
  python "$DICE_SGLANG/cuda_extra.py" "$CUDA_RELEASE" "$DICE_CUDA_HOME" libcurand libcublas cuda_nvrtc libcufft
  conda deactivate
}

step_models() {
  conda activate "$DICE_ENV"
  local pair repo rev dst
  for pair in "${CHECKPOINTS[@]}"; do
    read -r repo rev <<< "$pair"
    dst=$DICE_MODELS/$(basename "$repo")
    echo "== $repo @ $rev -> $dst"
    mkdir -p "$dst"
    hf download "$repo" --revision "$rev" --local-dir "$dst" > /dev/null
    rm -rf "$dst/.cache"
  done
  conda deactivate
}

step_data() {
  local src=$DICE_THIRD_PARTY/Model-Optimizer
  if ! conda env list | grep -q "^$DICE_ENV-data "; then conda create -y -n "$DICE_ENV-data" python=3.12; fi
  conda activate "$DICE_ENV-data"
  pip install datasets tiktoken pandas pyarrow
  if [[ ! -d $src/.git ]]; then git clone "$SPEED_BENCH_TOOLS_REPO" "$src"; fi
  git -C "$src" checkout -q "$SPEED_BENCH_TOOLS_COMMIT"
  (cd "$src/examples/specdec_bench" && python prepare_data.py --dataset speed --config qualitative --output_dir "$DICE_DATA/prepared")
  python "$DICE_SGLANG/prepare_data.py" "$DICE_DATA" "$DICE_DATA/prepared/speed/qualitative/test.parquet"
  conda deactivate
}

step_check() {
  conda activate "$DICE_ENV"
  python -c "import sglang, eagle_harness; print('sglang', sglang.__version__, 'eagle_harness', eagle_harness.__version__)"
  PYTHONPATH=$DICE_THIRD_PARTY/eagle4-dice python -c "import eagle_harness.sglang.dice, eagle_harness.kernels.dice; print('EAGLE-4 with DICE:', eagle_harness.__file__)"
  conda deactivate
  nvidia-smi --query-gpu=index,name,memory.total --format=csv
}

for s in $STEPS; do echo "######## setup: $s"; "step_$s"; done
echo "setup done: $STEPS"

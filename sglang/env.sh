# Settings of the SGLang rows of Table 1. Sourced by setup.sh and run.sh; override any of them in the environment.

export DICE_SGLANG=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

export CONDA_SH=${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}
export DICE_ENV=${DICE_ENV:-dice-sglang}                                     # conda environment
export DICE_MODELS=${DICE_MODELS:-$DICE_SGLANG/models}                       # one directory per checkpoint, named after the repository
export DICE_DATA=${DICE_DATA:-$DICE_SGLANG/data}                             # benchmark files written by prepare_data.py
export DICE_THIRD_PARTY=${DICE_THIRD_PARTY:-$DICE_SGLANG/third_party}        # EAGLE-4 checkout and the CUDA toolkit
export DICE_CUDA_HOME=${DICE_CUDA_HOME:-$DICE_THIRD_PARTY/cuda-13.0.3}
export GPUS=${GPUS:-0,1,2,3}                                                 # GPUs of one server (MiMo-7B uses the first)

# EAGLE-4 release 0.1.4 and the SGLang build that ships with it
EAGLE4_REPO=https://github.com/eagle-hq/EAGLE-4.git
EAGLE4_COMMIT=3e20798bcce810486cd810ecf087936488106ae2
EAGLE_HARNESS_VERSION=0.1.4
SGLANG_VERSION=0.5.23.dev252+eagle.9
CUDA_RELEASE=13.0.3

# official SPEED-Bench preparation
SPEED_BENCH_TOOLS_REPO=https://github.com/NVIDIA/Model-Optimizer.git
SPEED_BENCH_TOOLS_COMMIT=86c2177e9f5d8a9c3a0efeaa3cebad6cd57733e0

# checkpoints: repository and revision
CHECKPOINTS=(
  "Qwen/Qwen3.8-27B 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
  "Qwen/Qwen3.6-35B-A3B 995ad96eacd98c81ed38be0c5b274b04031597b0"
  "TencentBAC/FastMTP 70b34477e1f274516ddadf778dd96a7f037bf176"
  "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16 fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe"
  "EAGLE-Corp/Qwen3.8-27B-EAGLE4 f58a5985223040552ad404fba98f0dd27f5f676a"
  "EAGLE-Corp/Nemotron-3.5-Super-VL-120B-A12B-EAGLE4 41489e4ba72e079f9ddfd583b5e3fa2155d29cf0"
)

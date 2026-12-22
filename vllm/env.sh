# Versions and paths. Sourced by setup.sh and run.sh; override the exported variables in the environment.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export CONDA_SH=${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}
export DICE_ENV=${DICE_ENV:-dice-vllm}     # conda environment
export GPUS=${GPUS:-0,1,2,3}               # four GPUs (tensor parallel)
export PORT=${PORT:-31000}
export BUILD=${BUILD:-$HERE/build}         # patched EAGLE-4 and the model links
export DATA=${DATA:-$HERE/data}            # benchmark prompts
export RESULTS=${RESULTS:-$HERE/results}

EAGLE4_REPO=https://github.com/eagle-hq/EAGLE-4.git
EAGLE4_COMMIT=3e20798bcce810486cd810ecf087936488106ae2   # release 0.1.4
EAGLE_HARNESS_VERSION=0.1.4
VLLM_VERSION=0.32.0rc1.dev283+eagle.5
WHEELS="--extra-index-url https://eagle-hq.github.io/EAGLE-4/whl/cu130/ --extra-index-url https://download.pytorch.org/whl/cu130"

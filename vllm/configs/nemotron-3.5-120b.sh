# Nemotron-3.5-120B-A12B / EAGLE-4
TARGET_REPO=nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16
TARGET_REV=fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe
DRAFT_REPO=EAGLE-Corp/Nemotron-3.5-Super-VL-120B-A12B-EAGLE4
DRAFT_REV=41489e4ba72e079f9ddfd583b5e3fa2155d29cf0
SERVER_FLAGS="--language-model-only --mamba-ssm-cache-dtype float32"   # vllm serve flags of this row, every arm
CUDAGRAPH_MAX=""                                 # max_cudagraph_capture_size, every arm
TREE_TOP_K=4                                     # children per node
TREE_DEPTH=12                                    # draft steps
TREE_WIDTH=8                                     # verified nodes
COST_TABLES=""                                   # data_path of the tree
DRAFT_ENV="EH_DRAFT_MOE_QUANT=fp8_per_tensor"    # environment of the drafter, Baseline and DICE: FP8 draft experts
DICE="noise=0.694,scale=1.357"                   # 1/alpha, sigma/alpha with alpha = 1.442, sigma = 1.957

# Qwen3.8-27B / EAGLE-4
TARGET_REPO=Qwen/Qwen3.8-27B
TARGET_REV=1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
DRAFT_REPO=EAGLE-Corp/Qwen3.8-27B-EAGLE4
DRAFT_REV=f58a5985223040552ad404fba98f0dd27f5f676a
SERVER_FLAGS=""                                  # vllm serve flags of this row, every arm
CUDAGRAPH_MAX=512                                # max_cudagraph_capture_size, every arm
TREE_TOP_K=4                                     # children per node
TREE_DEPTH=14                                    # draft steps
TREE_WIDTH=16                                    # verified nodes
COST_TABLES=configs/qwen3.8-27b/cost_tables      # data_path of the tree
DRAFT_ENV=""                                     # environment of the drafter, Baseline and DICE
DICE="noise=0.894,scale=1.164"                   # 1/alpha, sigma/alpha with alpha = 1.119, sigma = 1.302

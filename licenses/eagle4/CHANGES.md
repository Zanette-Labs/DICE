# Eagle 4 files in this repository

This project includes or is derived from Eagle 4 technology developed by Eagle AI Corp. It is not an official Eagle AI Corp project. Eagle 4 is provided under the Eagle 4 Source-Available License, which is not an OSI-approved open-source license and incorporates the Eagle Trademark Policy. The `LICENSE` and `NOTICE` files in this directory accompany this distribution, and the Eagle Trademark Policy is `TRADEMARKS.md` in the [EAGLE-4 repository](https://github.com/eagle-hq/EAGLE-4). Downloading, cloning, forking, copying, accessing, modifying, using, hosting, distributing, or otherwise exercising any licensed right in the files listed below constitutes acceptance of that license and policy.

EAGLE, Eagle 4, EAGLE-Harness, EAGLE Efficient LM Head, and associated logos are trademarks or other protected designations of Eagle AI Corp. This project is an independent modification. It is not affiliated with, certified by, sponsored by, or endorsed by Eagle AI Corp. References to Eagle 4 identify the technology used.

## Modification notice

The files below modify or derive from Eagle 4 release 0.1.4 (commit `3e20798bcce810486cd810ecf087936488106ae2`). They are not an official Eagle 4 release and are provided subject to the Eagle 4 Source-Available License. Modified by Guanning Zeng and Andrea Zanette (Carnegie Mellon University), December 22, 2026.

### `sglang/eagle4/dice-eagle4.patch`

| File | Change |
|------|--------|
| `eagle_harness/kernels/dice.py` | New file. Kernels for the shared Gumbel draws and the DICE child scores. |
| `eagle_harness/sglang/dice.py` | New file. The DICE tree, enabled by `EAGLE_DICE`. |
| `eagle_harness/sglang/draft_extend.py` | Passes the accepted lengths to the DICE tree. |
| `eagle_harness/sglang/draft_steps.py` | Builds the DICE tree when `EAGLE_DICE` is set. |
| `eagle_harness/sglang/drafter.py` | Keeps the fixed-depth path for trees drafted to the planned depth. |
| `eagle_harness/sglang/plugin.py` | Installs the DICE sampler when `EAGLE_DICE` is set. |
| `eagle_harness/sglang/sampled_tree.py` | Adds the `fixed_depth` attribute. |
| `eagle_harness/sglang/verify_step.py` | Fused accept for requests whose target tokens carry the shared draws, and a larger graph limit. |
| `eagle_harness/sglang/worker.py` | Routes the rounds of DICE requests to the Gumbel-max verification. |

### `vllm/patches/eagle4-v0.1.4.patch`

| File | Change |
|------|--------|
| `eagle_harness/vllm/candidate_gather.py` | Alignment of the per-rank candidate chunks. |
| `eagle_harness/vllm/gdn_tree_verify.py` | One program per layer and split for the state moves. |
| `eagle_harness/vllm/model_rows.py` | Fused draft-row launches and a full embedding table on every rank. |
| `eagle_harness/vllm/models.py` | `EH_DRAFT_MOE_QUANT` and the column-sharded FC. |
| `eagle_harness/vllm/plugin.py` | Installs DICE and the shard verification. |
| `eagle_harness/vllm/speculator.py` | Fused gather and norm of the auxiliary states. |
| `eagle_harness/vllm/tree_accept.py` | Gumbel-max verification on the vocabulary shards. |
| `eagle_harness/vllm/tree_drafter.py` | Nested conditional capture and depth-first verify rows. |

### `vllm/harness/eagle_harness/`

| File | Change |
|------|--------|
| `kernels/dice.py` | New file. Kernel for the DICE child scores. |
| `kernels/dfs_rows.py` | New file. Depth-first order of the verify rows. |
| `vllm/dice.py` | New file. DICE on the tree drafter, enabled by `EH_DICE`. |
| `vllm/fused_rows.py` | New file. Fused draft-row launches. |
| `vllm/shard_verify.py` | New file. Gumbel-max verification on the vocabulary shards. |

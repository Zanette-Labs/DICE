<div align="center">

# Speculative Decoding Is Less Speculative Than You Think

</div>

This is the official implementation of our paper "<strong>Speculative Decoding Is Less Speculative Than You Think</strong>" by Guanning Zeng and Andrea Zanette.

<div align="center">
<a href="https://zanette-labs.github.io/dice.github.io/">
    <img src="https://img.shields.io/badge/Website-%231e37ff?style=for-the-badge"></a>
<a href="https://arxiv.org/abs/2611.27891">
    <img src="https://img.shields.io/badge/Paper-%23FF2442?style=for-the-badge"></a>
<a href="https://github.com/Zanette-Labs/DICE">
    <img src="https://img.shields.io/badge/Code-%2300B4D8?style=for-the-badge"></a>
</div>

## Overview

DICE (Draw-Informed Candidate Selection) samples the random draws of verification before drafting and shares them between the drafter and the verifier. The drafter combines the known draws with its own predictions to decide which continuations to prepare. No drafter is retrained and the output distribution of the target model is unchanged.

This repository contains the code for Table 1 of the paper. Each directory runs autoregressive decoding (`ar`), the drafter's released implementation (`baseline`) and DICE (`dice`) on Spec-Bench and SPEED-Bench.

| Directory | Drafter | Serving stack | Entry point |
|-----------|---------|---------------|-------------|
| `opttree/` | Standalone models (OPT-Tree) | Hugging Face Transformers | `run_opttree.py` |
| `eagle/` | EAGLE-2, EAGLE-3 | Hugging Face Transformers | `run_table1.py` |
| `sglang/` | MTP, EAGLE-4 | SGLang | `run.sh` |
| `vllm/` | EAGLE-4 | vLLM | `run.sh` |

## Installation

```bash
git clone https://github.com/Zanette-Labs/DICE.git
cd DICE/<directory>
bash setup.sh
```

Each directory has its own environment. Its README gives the full setup and the data preparation.

## Running

**Standalone drafters (OPT-Tree).**

```bash
cd opttree
python run_opttree.py --pair llama-3.1-70b_llama-3.2-1b --bench specbench --arm ar,baseline,dice --seed 0
python summarize.py --pair llama-3.1-70b_llama-3.2-1b
```

**EAGLE-2 and EAGLE-3.**

```bash
cd eagle
python run_table1.py --pair llama31-8b --bench specbench --seed 1234
python summarize.py
```

**MTP and EAGLE-4 in SGLang.**

```bash
cd sglang
bash run.sh qwen3.8-mtp dice specbench
python summarize.py
```

**EAGLE-4 in vLLM.**

```bash
cd vllm
bash run.sh qwen3.8-27b dice specbench
python summarize.py
```

The README of each directory lists the commands for every row of the table.

## Acknowledgements

This codebase builds on [OPT-Tree](https://github.com/jikai0Wang/OPT-Tree), [EAGLE](https://github.com/SafeAILab/EAGLE), [EAGLE-4](https://github.com/eagle-hq/EAGLE-4), [SGLang](https://github.com/sgl-project/sglang) and [vLLM](https://github.com/vllm-project/vllm), and evaluates on [Spec-Bench](https://github.com/hemingkx/Spec-Bench) and [SPEED-Bench](https://github.com/NVIDIA/Model-Optimizer).

## License

The files under `sglang/eagle4/` and `vllm/` that modify or derive from EAGLE-4 include or are derived from Eagle 4 technology developed by Eagle AI Corp. This is not an official Eagle AI Corp project. Those files are subject to the Eagle 4 Source-Available License, which is not an OSI-approved open-source license and incorporates the Eagle Trademark Policy, and downloading, cloning, forking, copying, accessing, modifying, using, hosting, distributing, or otherwise exercising any licensed right in them constitutes acceptance of that license and policy. The license, the notice and the list of modified files are in [`licenses/eagle4/`](licenses/eagle4/). The EAGLE patch under `eagle/` is derived from [EAGLE](https://github.com/SafeAILab/EAGLE), licensed under Apache-2.0 ([`licenses/eagle/`](licenses/eagle/)).

## Citation

```
@article{zeng2026dice,
  title   = {Speculative Decoding Is Less Speculative Than You Think},
  author  = {Zeng, Guanning and Zanette, Andrea},
  journal = {arXiv preprint arXiv:2611.27891},
  year    = {2026}
}
```

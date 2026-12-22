# DICE with EAGLE-4 drafters in vLLM

Table 1 rows Qwen3.8-27B / EAGLE-4 / vLLM and Nemotron-3.5-120B-A12B / EAGLE-4 / vLLM.

Requirements: four H200 GPUs, conda, and a CUDA 13 toolkit with `nvcc` in `CUDA_HOME`.

## Setup

```bash
bash setup.sh                                  # conda env, EAGLE-4 0.1.4 + DICE, checkpoints
bash setup.sh data <SPEED-Bench qualitative parquet>
```

The SPEED-Bench parquet comes from `python prepare_data.py --dataset speed --config qualitative` in
[NVIDIA/Model-Optimizer](https://github.com/NVIDIA/Model-Optimizer), `examples/specdec_bench`.

## Run

```bash
bash run.sh <row> <arm> <bench> [run]
python summarize.py
```

| | values |
|---|---|
| `row` | `qwen3.8-27b`, `nemotron-3.5-120b` |
| `arm` | `ar`, `baseline`, `dice` |
| `bench` | `specbench`, `speedbench` |
| `run` | `1`, `2`, `3` |

All cells of one row:

```bash
for run in 1 2 3; do for bench in specbench speedbench; do for arm in ar baseline dice; do
  bash run.sh qwen3.8-27b $arm $bench $run
done; done; done
```

`summarize.py` prints tokens/s, the speedup over AR and τ for every cell, pooled over the runs.

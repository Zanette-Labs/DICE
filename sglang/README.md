# DICE in SGLang

Table 1 rows served by SGLang, at temperature 1 on four H200 GPUs.

| row | target | drafter | baseline | DICE |
|---|---|---|---|---|
| `qwen3.8-mtp` | Qwen/Qwen3.8-27B | MTP module | 5-1-6, rejection sampling | 5-4-16 |
| `qwen3.6-mtp` | Qwen/Qwen3.6-35B-A3B | MTP module | 5-1-6, rejection sampling | 5-4-12 |
| `mimo-mtp` | TencentBAC/FastMTP | MTP module | 5-4-16 (Spec-Bench), 4-4-12 (SPEED-Bench) | 5-4-16 |
| `qwen3.8-eagle4` | Qwen/Qwen3.8-27B | EAGLE-Corp/Qwen3.8-27B-EAGLE4 | 12-4-16, serve mode | 12-4-16, serve mode |
| `nemotron-eagle4` | nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16 | EAGLE-Corp/Nemotron-3.5-Super-VL-120B-A12B-EAGLE4 | 12-4-16, serve mode | 12-4-16, serve mode |

Trees are steps-children-verified tokens. All settings are in `rows.sh`, `run.sh` and `env.sh`.

## Setup

```bash
bash setup.sh        # conda env, EAGLE-4 0.1.4 with eagle4/dice-eagle4.patch, CUDA toolkit, checkpoints, benchmarks
```

## Run

```bash
bash run.sh <row> <arm> <bench> [run]     # arm: ar | baseline | dice    bench: specbench | speedbench    run: 1 | 2 | 3
```

All of Table 1:

```bash
for row in qwen3.8-mtp qwen3.6-mtp mimo-mtp qwen3.8-eagle4 nemotron-eagle4; do
  for run in 1 2 3; do for bench in specbench speedbench; do for arm in ar baseline dice; do
    bash run.sh $row $arm $bench $run
  done; done; done
done
python summarize.py  # tokens/s, speedup over AR, tau
```

Outputs are written to `results/`.

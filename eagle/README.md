# EAGLE-2 / EAGLE-3 (Hugging Face Transformers)

AR, Baseline (the released [EAGLE](https://github.com/SafeAILab/EAGLE) dynamic tree) and DICE for the six EAGLE-2 / EAGLE-3 rows of Table 1.

## Setup

```bash
conda create -n dice-eagle python=3.10 -y && conda activate dice-eagle
bash setup.sh    # clones EAGLE, applies patches/eagle.patch, installs requirements.txt

# Spec-Bench and SPEED-Bench
git clone https://github.com/hemingkx/Spec-Bench.git
git clone https://github.com/NVIDIA/Model-Optimizer.git
(cd Model-Optimizer/examples/specdec_bench && pip install -r requirements.txt && python prepare_data.py --dataset speed --config qualitative)
python prep_data.py --spec-bench Spec-Bench/data/spec_bench/question.jsonl \
    --speed-bench Model-Optimizer/examples/specdec_bench/data/speed/qualitative/test.parquet
```

## Running

| `--pair` | Target | EAGLE head | GPUs |
|---|---|---|---|
| `qwen2-7b` | Qwen/Qwen2-7B-Instruct | yuhuili/EAGLE-Qwen2-7B-Instruct | 1 |
| `qwen2-72b` | Qwen/Qwen2-72B-Instruct | yuhuili/EAGLE-Qwen2-72B-Instruct | 2 |
| `mixtral-8x7b` | mistralai/Mixtral-8x7B-Instruct-v0.1 | yuhuili/EAGLE-mixtral-instruct-8x7B | 1 |
| `llama31-8b` | meta-llama/Llama-3.1-8B-Instruct | yuhuili/EAGLE3-LLaMA3.1-Instruct-8B | 1 |
| `llama31-70b` | meta-llama/Llama-3.1-70B-Instruct | yuhuili/EAGLE3-LLaMA3.3-Instruct-70B | 2 |
| `deepseek-8b` | deepseek-ai/DeepSeek-R1-Distill-Llama-8B | yuhuili/EAGLE3-DeepSeek-R1-Distill-LLaMA-8B | 1 |

```bash
for seed in 1234 1235 1236; do
  for pair in qwen2-7b qwen2-72b mixtral-8x7b llama31-8b llama31-70b deepseek-8b; do
    python run_table1.py --pair $pair --bench specbench --seed $seed
  done
  for pair in qwen2-7b qwen2-72b mixtral-8x7b llama31-70b deepseek-8b; do
    python run_table1.py --pair $pair --bench speedbench --seed $seed
  done
  python run_table1.py --pair llama31-8b --bench speedbench --seed $seed --top-p 0.99
done
python summarize.py    # tokens/s, speedup over AR, tau and the gain of DICE over Baseline
```

Each command runs the three arms; `--arms ar`, `--arms baseline` or `--arms dice` runs one, and `--shard <j>` runs one shard of the benchmark.
The settings of every pair, with its (alpha, sigma), are in `configs/pairs.json`.

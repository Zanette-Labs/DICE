# Standalone drafters (OPT-Tree, Hugging Face Transformers)

AR, Baseline ([OPT-Tree](https://github.com/jikai0Wang/OPT-Tree)) and DICE for the five standalone-drafter rows of Table 1.

## Setup

```bash
conda create -y -n dice-opttree python=3.10 && conda activate dice-opttree
pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
./setup.sh   # OPT-Tree at commit 8102cb2 + patches/opttree.patch + dice/*.py, Spec-Bench questions
python data/prepare_speedbench.py /path/to/speed/qualitative/test.parquet
```

`test.parquet` is the output of `python prepare_data.py --dataset speed --config qualitative` in
[NVIDIA/Model-Optimizer](https://github.com/NVIDIA/Model-Optimizer), `examples/specdec_bench`.

## Run

```bash
export CUDA_VISIBLE_DEVICES=0,1   # number of GPUs: see the table
for BENCH in specbench speedbench; do
  python run_opttree.py --pair $PAIR --bench $BENCH --arm ar,baseline,dice --seed 0
  python run_opttree.py --pair $PAIR --bench $BENCH --arm baseline,dice --seed 1
done
python summarize.py --pair $PAIR   # tok/s, x AR, tau, gain
```

| `PAIR` | Target / Drafter | GPUs |
|---|---|---|
| `vicuna-33b_vicuna-7b` | Vicuna-33B / Vicuna-7B | 1 |
| `qwen2-72b_qwen2-7b` | Qwen2-72B / Qwen2-7B | 2 |
| `llama-3.1-70b_llama-3.2-1b` | Llama-3.1-70B / Llama-3.2-1B | 2 |
| `llama-3.1-70b_llama-3.1-8b` | Llama-3.1-70B / Llama-3.1-8B | 2 |
| `deepseek-r1-70b_deepseek-r1-8b` | DeepSeek-R1-Distill-Llama-70B / -8B | 2 |

`--arm` also takes a single arm (`ar`, `baseline` or `dice`). Checkpoints, tree sizes and (alpha, sigma) of every
pair are in `configs/pairs.json`.

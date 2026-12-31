# LEEPS

Official implementation of LEEPS for reinforcement learning with verifiable rewards (RLVR).

LEEPS is built upon the [VERL](https://github.com/volcengine/verl) framework and retains its Apache-2.0 licensing and attribution notices.

## 📁 Structure

```text
LEEPS/
├── recipe/leeps/   # Training code and reward function
├── verl/           # VERL training framework
├── configs/        # Training launchers
├── eval/           # Evaluation and checkpoint conversion
├── dataset/        # Dataset preparation
└── analysis/       # Latent-guided exploration analysis
```

## ⚙️ Installation

Python 3.10, Linux, and NVIDIA CUDA are required.

```bash
PYTHON_BIN=python3.10 \
FLASH_ATTN_WHEEL=/path/to/flash_attn.whl \
bash prepare.sh
```

`FLASH_ATTN_WHEEL` can be omitted if FlashAttention 2.8.3 is already installed.

## 🗂️ Data Preparation

Prepare DAPO-Math-17K for training:

```bash
python dataset/prepare_dapo.py \
  --input /path/to/dapo-math-17k.parquet \
  --output dataset/dapo-math-17k.parquet
```

Prepare the OOD benchmarks:

```bash
python dataset/prepare_ood.py \
  --input_dir /path/to/ood/raw \
  --output_dir dataset/OOD/processed
```

## 🔬 Latent-Guided Exploration Analysis

Generate and score eight rollouts per prompt:

```bash
python analysis/latent_guided_exploration/qa.py \
  --model_path /path/to/Qwen2.5-Math-1.5B \
  --data_path /path/to/dapo/data.jsonl \
  --output_dir outputs/latent_guided_exploration \
  --tp_size 8 \
  --n_rollouts 8
```

Evaluate the non-trivial prediction AUROC of every hidden-state layer:

```bash
python analysis/latent_guided_exploration/knn_hiddenstate_acc_auroc_probe.py \
  --scored_files outputs/latent_guided_exploration/scored_data_Qwen2.5-Math-1.5B.jsonl \
  --embedding_model /path/to/Qwen2.5-Math-1.5B \
  --output_dir outputs/latent_guided_exploration/auroc_1.5b \
  --all_layers \
  --k 64 \
  --device cuda:0
```

## 🚀 Training

Set the model and dataset paths, then run the corresponding launcher:

```bash
MODEL_PATH=/path/to/Qwen2.5-Math-1.5B \
TRAIN_FILE=/path/to/train.parquet \
TEST_FILE=/path/to/test.parquet \
CKPTS_DIR=/path/to/checkpoints/leeps-1.5b \
bash configs/math_verl_qwen2.5_1.5b_leeps.sh
```

```bash
MODEL_PATH=/path/to/Qwen2.5-Math-7B \
TRAIN_FILE=/path/to/train.parquet \
TEST_FILE=/path/to/test.parquet \
CKPTS_DIR=/path/to/checkpoints/leeps-7b \
bash configs/math_verl_qwen2.5_7b_leeps.sh
```

`MODEL_PATH`, `TRAIN_FILE`, and `TEST_FILE` are required. `CKPTS_DIR` is optional.

## 🔄 Checkpoint Conversion

Convert a VERL FSDP checkpoint to Hugging Face format:

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python eval/model_merger.py merge \
  --backend fsdp \
  --local_dir /path/to/global_step_N/actor \
  --target_dir /path/to/global_step_N/hf_merged
```

## 📊 Evaluation

In-domain math benchmarks:

```bash
python eval/eval_benchmarks_rule.py \
  --model_path /path/to/hf_merged \
  --dataset_dir /path/to/math/benchmarks \
  --output_dir outputs/eval_results
```

Use `--model_paths` for comma-separated model paths or `--model_list` for a file containing one model path per line. Add `--use_math_verify` to use Math-Verify scoring.

OOD benchmarks:

```bash
python eval/eval_ood.py \
  --model_path /path/to/hf_merged \
  --dataset_dir /path/to/ood/processed \
  --output_dir outputs/eval_ood
```

Evaluation results are saved under the specified `--output_dir`.

## 📚 Citation

If you find this work useful for your research, please cite our paper :)

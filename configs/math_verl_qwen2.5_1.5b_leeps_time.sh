#!/usr/bin/env bash
# Source: baselines/DPS/configs/math_verl_qwen2.5_1.5b_knn_time.sh
# Public-release adaptation: portable paths, public experiment/module naming, and output-directory setup
# Released experiment: LEEPS time profiling.
# LEEPS-TIME Training Script for Qwen2.5-Math-1.5B
# Based on math_verl_1.5b_dps.sh, adapted for Qwen2.5-Math-1.5B model
#
# Key differences from DeepSeek-R1-Distill-Qwen-1.5B:
#   - Model path changed to Qwen2.5-Math-1.5B
#   - Data paths aligned with verl/configs settings (dapo-math-17k, aime-2024)
#   - max_response_length adjusted to 3072 (same as verl Qwen2.5 config)
#
# Usage:
#   ./math_verl_qwen2.5_1.5b_leeps_time.sh [additional overrides]

set -xeuo pipefail


project_name='math'
exp_name=${EXP_NAME:-verl-qwen2.5-1.5b-math-leeps-time}

adv_estimator=grpo
remove_grpo_std_norm=${REMOVE_GRPO_STD_NORM:-False}
case "${remove_grpo_std_norm}" in
    True|true|1|yes|Yes|on|ON)
        norm_adv_by_std_in_grpo=False
        ;;
    *)
        norm_adv_by_std_in_grpo=True
        ;;
esac

use_kl_in_reward=False
kl_coef=0.0
use_kl_loss=False
kl_loss_coef=0.00

clip_ratio_low=0.2
clip_ratio_high=0.28

max_prompt_length=$((1024))
max_response_length=$((3072))
enable_overlong_buffer=False
overlong_buffer_len=$((1024 * 4))
overlong_penalty_factor=1.0

loss_agg_mode="token-mean"

enable_filter_groups=False
filter_groups_metric=acc
max_num_gen_batches=10
train_prompt_bsz=256
gen_prompt_bsz=$((train_prompt_bsz * 1))
train_prompt_mini_bsz=64
n_resp_per_prompt=8
total_epochs=${TOTAL_EPOCHS:-400}
total_training_steps=${TOTAL_TRAINING_STEPS:-2}
resume_mode=${RESUME_MODE:-disable}
resume_from_path=${RESUME_FROM_PATH:-null}

# LEEPS-TIME sampler
candidate_ratio=${CANDIDATE_RATIO:-16}
exploit_ratio=${EXPLOIT_RATIO:-0.85}
cold_start_steps=${COLD_START_STEPS:-5}
adaptive_explore=${ADAPTIVE_EXPLORE:-True}
adaptive_min_explore_ratio=${ADAPTIVE_MIN_EXPLORE_RATIO:-0.05}
adaptive_target_non_trivial_ratio=${ADAPTIVE_TARGET_NON_TRIVIAL_RATIO:-0.90}
adaptive_mix_window_steps=${ADAPTIVE_MIX_WINDOW_STEPS:-3}
adaptive_max_explore_ratio=${ADAPTIVE_MAX_EXPLORE_RATIO:-0.95}
explore_mode=${EXPLORE_MODE:-knn}
explore_seed=${EXPLORE_SEED:-42}
knn_k=${KNN_K:-64}
knn_candidate_k=${KNN_CANDIDATE_K:-1024}
knn_layer_index=${KNN_LAYER_INDEX:-22}
knn_embedding_batch_size=${KNN_EMBEDDING_BATCH_SIZE:-32}
knn_query_chunk_size=${KNN_QUERY_CHUNK_SIZE:-1024}
knn_device=${KNN_DEVICE:-auto}
knn_dtype=${KNN_DTYPE:-auto}
knn_num_gpus=${KNN_NUM_GPUS:-8}
knn_force_recompute=${KNN_FORCE_RECOMPUTE:-True}

# Ray
RAY_ADDRESS=${RAY_ADDRESS:-"http://localhost:8265"}
WORKING_DIR=${WORKING_DIR:-"${PWD}"}

NNODES=${NNODES:-1}
# Paths
RAY_DATA_HOME=${RAY_DATA_HOME:-"${PWD}"}
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to the Qwen2.5-Math-1.5B model directory}"
CKPTS_DIR="${CKPTS_DIR:-${PWD}/checkpoints/${exp_name}}"
TRAIN_FILE="${TRAIN_FILE:?Set TRAIN_FILE to the training parquet file}"
TEST_FILE="${TEST_FILE:?Set TEST_FILE to the validation parquet file}"
LOG_DIR=${LOG_DIR:-outputs-time}
mkdir -p "${LOG_DIR}"

# Algorithm
temperature=1.0
val_temperature=0.6
top_p=1.0
top_k=-1 # 0 for HF rollout, -1 for vLLM rollout

# Mathematically equivalent
use_dynamic_bsz=True
infer_micro_batch_size=null
train_micro_batch_size=null
offload=False

nohup python3 -m recipe.knn_time.main_our \
    data.train_files="${TRAIN_FILE}" \
    data.val_files="${TEST_FILE}" \
    data.prompt_key=prompt \
    data.truncation='left' \
    data.max_prompt_length=${max_prompt_length} \
    data.max_response_length=${max_response_length} \
    data.gen_batch_size=${gen_prompt_bsz} \
    data.train_batch_size=${train_prompt_bsz} \
    actor_rollout_ref.rollout.n=${n_resp_per_prompt} \
    actor_rollout_ref.actor.use_kl_loss=${use_kl_loss} \
    actor_rollout_ref.actor.kl_loss_coef=${kl_loss_coef} \
    actor_rollout_ref.actor.clip_ratio_low=${clip_ratio_low} \
    actor_rollout_ref.actor.clip_ratio_high=${clip_ratio_high} \
    actor_rollout_ref.actor.clip_ratio_c=10.0 \
    algorithm.adv_estimator=${adv_estimator} \
    algorithm.norm_adv_by_std_in_grpo=${norm_adv_by_std_in_grpo} \
    algorithm.use_kl_in_reward=${use_kl_in_reward} \
    algorithm.kl_ctrl.kl_coef=${kl_coef} \
    algorithm.filter_groups.enable=${enable_filter_groups} \
    algorithm.filter_groups.metric=${filter_groups_metric} \
    algorithm.filter_groups.max_num_gen_batches=${max_num_gen_batches} \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$(((max_prompt_length + max_response_length)*4)) \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$(((max_prompt_length + max_response_length)*4)) \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$(((max_prompt_length + max_response_length)*4)) \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.lr_warmup_steps=0 \
    actor_rollout_ref.actor.optim.weight_decay=0.1 \
    actor_rollout_ref.actor.ppo_mini_batch_size=${train_prompt_mini_bsz} \
    actor_rollout_ref.actor.ppo_micro_batch_size=${train_micro_batch_size} \
    actor_rollout_ref.actor.fsdp_config.param_offload=${offload} \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=${offload} \
    actor_rollout_ref.actor.entropy_coeff=0.001 \
    actor_rollout_ref.actor.grad_clip=1.0 \
    actor_rollout_ref.actor.loss_agg_mode=${loss_agg_mode} \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size=${infer_micro_batch_size} \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.max_num_batched_tokens=$((max_prompt_length + max_response_length)) \
    actor_rollout_ref.rollout.temperature=${temperature} \
    actor_rollout_ref.rollout.top_p=${top_p} \
    actor_rollout_ref.rollout.top_k="${top_k}" \
    actor_rollout_ref.rollout.val_kwargs.temperature=${val_temperature} \
    actor_rollout_ref.rollout.val_kwargs.top_p=${top_p} \
    actor_rollout_ref.rollout.val_kwargs.top_k="${top_k}" \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.n=16 \
    actor_rollout_ref.ref.log_prob_micro_batch_size=${infer_micro_batch_size} \
    actor_rollout_ref.ref.fsdp_config.param_offload=${offload} \
    actor_rollout_ref.ref.ulysses_sequence_parallel_size=1 \
    actor_rollout_ref.actor.fsdp_config.fsdp_size=-1 \
    reward_model.reward_manager=naive \
    reward_model.overlong_buffer.enable=${enable_overlong_buffer} \
    reward_model.overlong_buffer.len=${overlong_buffer_len} \
    reward_model.overlong_buffer.penalty_factor=${overlong_penalty_factor} \
    trainer.logger=['console'] \
    trainer.project_name="${project_name}" \
    trainer.experiment_name="${exp_name}" \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes="${NNODES}" \
    trainer.val_before_train=False \
    trainer.test_freq=0 \
    trainer.save_freq=20 \
    trainer.total_epochs=${total_epochs} \
    trainer.total_training_steps=${total_training_steps} \
    trainer.default_local_dir="${CKPTS_DIR}" \
    trainer.resume_mode=${resume_mode} \
    trainer.resume_from_path=${resume_from_path} \
    tasksampler.candidate_ratio=${candidate_ratio} \
    tasksampler.framework=knn_time \
    tasksampler.exploit_ratio=${exploit_ratio} \
    tasksampler.cold_start_steps=${cold_start_steps} \
    tasksampler.adaptive_explore=${adaptive_explore} \
    tasksampler.adaptive_min_explore_ratio=${adaptive_min_explore_ratio} \
    tasksampler.adaptive_target_non_trivial_ratio=${adaptive_target_non_trivial_ratio} \
    tasksampler.adaptive_mix_window_steps=${adaptive_mix_window_steps} \
    tasksampler.adaptive_max_explore_ratio=${adaptive_max_explore_ratio} \
    tasksampler.explore_mode=${explore_mode} \
    tasksampler.explore_seed=${explore_seed} \
    tasksampler.knn_k=${knn_k} \
    tasksampler.knn_candidate_k=${knn_candidate_k} \
    tasksampler.knn_layer_index=${knn_layer_index} \
    tasksampler.knn_embedding_batch_size=${knn_embedding_batch_size} \
    tasksampler.knn_query_chunk_size=${knn_query_chunk_size} \
    tasksampler.knn_device=${knn_device} \
    tasksampler.knn_dtype=${knn_dtype} \
    tasksampler.knn_num_gpus=${knn_num_gpus} \
    tasksampler.knn_force_recompute=${knn_force_recompute} \
    "${@:1}" > "${LOG_DIR}/${exp_name}.log" 2>&1 &

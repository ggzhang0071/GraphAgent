#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${script_dir}"

base_model="${GRAPHAGENT_BASE_MODEL:-${BASE_MODEL:-meta-llama/Meta-Llama-3-8B-Instruct}}"
resume_ckpt="${GRAPHAGENT_STAGE1_RESUME:-}"
train_gpus="${GRAPHAGENT_TRAIN_GPUS:-1}"
fsdp_cpu_offload="${GRAPHAGENT_FSDP_CPU_OFFLOAD:-False}"

num_epochs=5
context_len=8192

cmd=(python -u pl_train.py
    --model_name_or_path ${base_model} \
    --flash_attn True \
    --data_name stage_1_mix_with_higpt \
    --tune_graph_mlp_adapter True \
    --tune_embed_tokens True \
    --bf16 True \
    --output_dir ./checkpoints/higpt-stage1-llama3-MIX-WITH-HiGPT-epoch${num_epochs}-${context_len} \
    --num_train_epochs ${num_epochs} \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 8 \
    --save_every_n_epochs 2 \
    --learning_rate 3e-5 \
    --logging_steps 1 \
    --model_max_length 5120 \
    --gradient_checkpointing True \
    --lazy_preprocess True \
    --is_graph True \
    --gpus "${train_gpus}" \
    --fsdp_cpu_offload "${fsdp_cpu_offload}")

if [ -n "${resume_ckpt}" ]; then
    cmd+=(--resume "${resume_ckpt}")
fi

"${cmd[@]}"

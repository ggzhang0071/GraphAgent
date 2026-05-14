#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd "${script_dir}/.." && pwd)"
cd "${script_dir}"

export OPENAI_API_KEY="${OPENAI_API_KEY:-}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"

export SENTENCE_TRANSFORMER_MODEL_PATH="${SENTENCE_TRANSFORMER_MODEL_PATH:-sentence-transformers/all-mpnet-base-v2}"
export GRAPH_ACTION_MODEL_PATH="${GRAPH_ACTION_MODEL_PATH:-GraphAgent/GraphAgent-8B}"
export GRAPH_TOKENIZE_MODEL_PATH="${GRAPH_TOKENIZE_MODEL_PATH:-GraphAgent/GraphTokenizer}"
export LOCAL_PLANNER_MODEL="${LOCAL_PLANNER_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
export LOCAL_PLANNER_DEVICE="${LOCAL_PLANNER_DEVICE:-cuda:0}"
export LOCAL_PLANNER_DTYPE="${LOCAL_PLANNER_DTYPE:-auto}"
export SENTENCE_TRANSFORMER_DEVICE="${SENTENCE_TRANSFORMER_DEVICE:-cuda:0}"
export GRAPH_TOKENIZER_DEVICE="${GRAPH_TOKENIZER_DEVICE:-cuda:0}"
export GRAPH_ACTION_DEVICE_MAP="${GRAPH_ACTION_DEVICE_MAP:-balanced}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export GRAPH_ACTION_OFFLOAD_FOLDER="${GRAPH_ACTION_OFFLOAD_FOLDER:-${script_dir}/.cache/offload}"
export GRAPH_OUTPUT_DIR="${GRAPH_OUTPUT_DIR:-${script_dir}/outputs/graphs}"

mkdir -p "${GRAPH_ACTION_OFFLOAD_FOLDER}"
mkdir -p "${GRAPH_OUTPUT_DIR}"

if [ -z "${GRAPHAGENT_DEFAULT_CUDA_VISIBLE_DEVICES:-}" ]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
        GRAPHAGENT_DEFAULT_CUDA_VISIBLE_DEVICES="$(
            nvidia-smi --query-gpu=index --format=csv,noheader,nounits \
                | tr -d ' ' \
                | paste -sd, -
        )"
    else
        GRAPHAGENT_DEFAULT_CUDA_VISIBLE_DEVICES="0"
    fi
fi
export CUDA_VISIBLE_DEVICES="${GRAPHAGENT_CUDA_VISIBLE_DEVICES:-${GRAPHAGENT_DEFAULT_CUDA_VISIBLE_DEVICES}}"

PLANNER="${GRAPHAGENT_PLANNER:-local}"

echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<all>}"
echo "Planner=${PLANNER}"
echo "Repo dir=${repo_dir}"
echo "Inference dir=${script_dir}"
echo "GRAPH_OUTPUT_DIR=${GRAPH_OUTPUT_DIR}"
echo "HF_HOME=${HF_HOME}"
echo "GRAPH_ACTION_MODEL_PATH=${GRAPH_ACTION_MODEL_PATH}"
echo "GRAPH_TOKENIZE_MODEL_PATH=${GRAPH_TOKENIZE_MODEL_PATH}"
echo "SENTENCE_TRANSFORMER_MODEL_PATH=${SENTENCE_TRANSFORMER_MODEL_PATH}"
echo "LOCAL_PLANNER_DEVICE=${LOCAL_PLANNER_DEVICE}"
echo "SENTENCE_TRANSFORMER_DEVICE=${SENTENCE_TRANSFORMER_DEVICE}"
echo "GRAPH_TOKENIZER_DEVICE=${GRAPH_TOKENIZER_DEVICE}"
echo "GRAPH_ACTION_DEVICE_MAP=${GRAPH_ACTION_DEVICE_MAP}"
if [ -n "${GRAPH_ACTION_MAX_MEMORY:-}" ]; then
    echo "GRAPH_ACTION_MAX_MEMORY=${GRAPH_ACTION_MAX_MEMORY}"
fi

python serve_graph_agent.py --planner "${PLANNER}"

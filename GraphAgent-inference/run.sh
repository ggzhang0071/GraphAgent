export OPENAI_API_KEY=""
export SENTENCE_TRANSFORMER_MODEL_PATH="sentence-transformers/all-mpnet-base-v2"
export GRAPH_ACTION_MODEL_PATH="GraphAgent/GraphAgent-8B"
export GRAPH_TOKENIZE_MODEL_PATH="GraphAgent/GraphTokenizer"
export HF_ENDPOINT="https://hf-mirror.com"
export LOCAL_PLANNER_MODEL="Qwen/Qwen2.5-1.5B-Instruct"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Default to physical GPU 1 so GraphAgent does not use GPU 0.
# Change this value in code if you want to use another physical GPU.
GRAPHAGENT_DEFAULT_CUDA_VISIBLE_DEVICES="1"
export CUDA_VISIBLE_DEVICES="${GRAPHAGENT_CUDA_VISIBLE_DEVICES:-${GRAPHAGENT_DEFAULT_CUDA_VISIBLE_DEVICES}}"

PLANNER="${GRAPHAGENT_PLANNER:-local}"

echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<all>}"
echo "Planner=${PLANNER}"

python serve_graph_agent.py --planner $PLANNER

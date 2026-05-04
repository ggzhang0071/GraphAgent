export OPENAI_API_KEY=""
export SENTENCE_TRANSFORMER_MODEL_PATH="sentence-transformers/all-mpnet-base-v2"
export GRAPH_ACTION_MODEL_PATH="GraphAgent/GraphAgent-8B"
export GRAPH_TOKENIZE_MODEL_PATH="GraphAgent/GraphTokenizer"
export HF_ENDPOINT="https://hf-mirror.com"
export LOCAL_PLANNER_MODEL="Qwen/Qwen2.5-1.5B-Instruct"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PLANNER="local"

python serve_graph_agent.py --planner $PLANNER

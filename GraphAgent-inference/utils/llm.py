from langchain_openai import ChatOpenAI
from utils.args_parser import args
from langchain_core.runnables import RunnableLambda
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import torch
import os

def resolve_torch_device(device):
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        print(f"CUDA is not available, falling back LOCAL_PLANNER_DEVICE from {device} to cpu.")
        device = "cpu"
    return device

def resolve_torch_dtype(dtype_name, device):
    if dtype_name == "auto":
        return torch.float16 if device.startswith("cuda") else torch.float32
    dtype_by_name = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    if dtype_name not in dtype_by_name:
        raise ValueError(f"Unsupported LOCAL_PLANNER_DTYPE={dtype_name}")
    return dtype_by_name[dtype_name]

if args.planner == "gpt-3.5-turbo-0125":
    llm = ChatOpenAI(model="gpt-3.5-turbo-0125", temperature=0.2)
elif args.planner == "deepseek":
    llm = ChatOpenAI(base_url="https://api.deepseek.com/v1", model="deepseek-chat", temperature=0.2)
elif args.planner == "kimi":
    llm = ChatOpenAI(base_url="https://api.kimi.com/coding/v1", model="kimi-for-coding", temperature=0.2)
elif args.planner == "local":
    # Use a lightweight local model for task planning
    local_model_name = os.environ.get("LOCAL_PLANNER_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
    local_planner_max_new_tokens = int(os.environ.get("LOCAL_PLANNER_MAX_NEW_TOKENS", "512"))
    local_planner_device = resolve_torch_device(os.environ.get("LOCAL_PLANNER_DEVICE", "cpu"))
    local_planner_dtype = resolve_torch_dtype(os.environ.get("LOCAL_PLANNER_DTYPE", "auto"), local_planner_device)
    
    print(
        f"Loading local planner model: {local_model_name} "
        f"on {local_planner_device} with dtype={local_planner_dtype} ..."
    )
    tokenizer = AutoTokenizer.from_pretrained(local_model_name, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        local_model_name,
        torch_dtype=local_planner_dtype,
        trust_remote_code=True,
        local_files_only=True,
    )
    model.to(local_planner_device)
    model.eval()
    print(f"Local planner model loaded on {local_planner_device}.")
    
    def local_llm_invoke(input_data):
        """Wrapper to make local model compatible with langchain pipeline."""
        # Handle ChatPromptValue from langchain prompt template
        if hasattr(input_data, "to_messages"):
            lc_messages = input_data.to_messages()
            messages = []
            for msg in lc_messages:
                role = "user"
                if hasattr(msg, "type"):
                    if msg.type == "system":
                        role = "system"
                    elif msg.type == "human":
                        role = "user"
                    elif msg.type == "ai":
                        role = "assistant"
                content = msg.content if hasattr(msg, "content") else str(msg)
                messages.append({"role": role, "content": content})
        elif isinstance(input_data, dict):
            messages = input_data.get("messages", [])
            if not messages:
                text = input_data.get("input", str(input_data))
                messages = [{"role": "user", "content": text}]
        else:
            messages = [{"role": "user", "content": str(input_data)}]
        
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
        
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=local_planner_max_new_tokens,
            temperature=0.2,
            do_sample=True,
        )
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return response.strip()
    
    llm = RunnableLambda(local_llm_invoke)

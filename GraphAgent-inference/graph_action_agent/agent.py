from graph_action_agent.graphllm.graphllm import HeteroGraphLLMForCausalLM
import transformers
from transformers import get_cosine_schedule_with_warmup, StoppingCriteria, AutoConfig, pipeline
import torch
from graph_tokenizer.build_input import build_input
from graph_tokenizer.graph_tokenizer import DEFAULT_GRAPH_PATCH_TOKEN, DEFAULT_G_START_TOKEN, DEFAULT_G_END_TOKEN
from accelerate import load_checkpoint_and_dispatch, init_empty_weights
import os
import json
from colorama import Fore, Style
from huggingface_hub import snapshot_download


def parse_max_memory(max_memory):
    if not max_memory:
        return None

    parsed = json.loads(max_memory)
    return {
        int(key) if isinstance(key, str) and key.isdigit() else key: value
        for key, value in parsed.items()
    }

def parse_device_map(device_map):
    if not device_map:
        return "auto"
    if device_map in {"auto", "balanced", "balanced_low_0", "sequential"}:
        return device_map
    if device_map == "cpu" or device_map.startswith("cuda"):
        return {"": device_map}
    if device_map.isdigit():
        return {"": int(device_map)}

    parsed = json.loads(device_map)
    return {
        int(key) if isinstance(key, str) and key.isdigit() else key: value
        for key, value in parsed.items()
    }


class GraphActionAgent:
    def __init__(self):
        model_path = os.environ['GRAPH_ACTION_MODEL_PATH']
        device_map = parse_device_map(os.environ.get("GRAPH_ACTION_DEVICE_MAP", "auto"))
        max_memory = parse_max_memory(os.environ.get("GRAPH_ACTION_MAX_MEMORY"))
        offload_folder = os.environ.get("GRAPH_ACTION_OFFLOAD_FOLDER")
        self.max_new_tokens = int(os.environ.get("GRAPH_ACTION_MAX_NEW_TOKENS", "512"))
        
        # Download model from HuggingFace Hub if not cached locally
        if not os.path.exists(model_path):
            print(f"Downloading model {model_path} from HuggingFace Hub...")
            model_path = snapshot_download(repo_id=model_path)
            print(f"Model downloaded to: {model_path}")
        
        visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "<all>")
        print(
            f"GraphActionAgent CUDA_VISIBLE_DEVICES={visible_devices}; "
            f"torch sees {torch.cuda.device_count()} CUDA device(s); "
            f"device_map={device_map}; "
            f"max_new_tokens={self.max_new_tokens}"
        )
        if max_memory is not None:
            print(f"GraphActionAgent max_memory={max_memory}")
        if offload_folder:
            os.makedirs(offload_folder, exist_ok=True)
            print(f"GraphActionAgent offload_folder={offload_folder}")

        model_kwargs = {
            "device_map": device_map,
            "torch_dtype": torch.float16,
            "low_cpu_mem_usage": True,
        }
        if max_memory is not None:
            model_kwargs["max_memory"] = max_memory
        if offload_folder:
            model_kwargs["offload_folder"] = offload_folder

        torch.cuda.empty_cache()
        self.llm = HeteroGraphLLMForCausalLM.from_pretrained(
            model_path,
            **model_kwargs,
        )
        if hasattr(self.llm, "hf_device_map"):
            print(f"GraphActionAgent hf_device_map={self.llm.hf_device_map}")
        self.llm.model.graph_tower = "MetaHGT_imdb_dblp_epoch5"
        self.llm.eval()

        tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_path,
            model_max_length=8192,
        )
        eot = "<|eot_id|>"
        eot_id = tokenizer.convert_tokens_to_ids(eot)
        tokenizer.pad_token = eot
        tokenizer.pad_token_id = eot_id
        tokenizer.add_tokens([DEFAULT_GRAPH_PATCH_TOKEN], special_tokens=True)
        tokenizer.add_tokens([DEFAULT_G_START_TOKEN, DEFAULT_G_END_TOKEN], special_tokens=True)
        self.tokenizer = tokenizer

    def invoke(self, user_instruction, pyg_graph, task_type):
        action_agent_input = build_input(user_instruction, pyg_graph, task_type, self.tokenizer)
        action_agent_output = self.inference(action_agent_input)
        return action_agent_output

    @torch.no_grad()
    def inference(self, input):
        terminators = [
            self.tokenizer.eos_token_id,
            self.tokenizer.convert_tokens_to_ids("<|eot_id|>")
        ]

        input_ids = input["input_ids"].to(self.llm.device)
        torch.cuda.empty_cache()

        output_ids = self.llm.generate(
                input_ids,
                attention_mask=input["attention_mask"],
                graph_data=input["graph_data"],
                hetero_key_order = input["hetero_key_order"], 
                do_sample=True,
                temperature=0.6,
                max_new_tokens=self.max_new_tokens,
                top_p=0.9,
                eos_token_id=terminators,
                pad_token_id=self.tokenizer.pad_token_id,
                bos_token_id=self.tokenizer.bos_token_id,
        )

        input_token_len = input_ids.shape[1]
        n_diff_input_output = (input_ids != output_ids[:, :input_token_len]).sum().item()
        if n_diff_input_output > 0:
            print(f'[Warning] {n_diff_input_output} output_ids are not the same as the input_ids')
        outputs = self.tokenizer.batch_decode(output_ids[:, input_token_len:], skip_special_tokens=True)[0]
        outputs = outputs.strip()
        return outputs

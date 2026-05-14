import sys
import os
from pathlib import Path

# Keep this before importing modules that may import torch.
# It makes `python serve_graph_agent.py ...` use physical GPU 1 by default too.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

from utils.storage import mem_store
from utils.args_parser import args
from task_planning_agent.agent import agent as task_planning_agent
from graph_generation_agent.agent import agent as graph_generation_agent
from graph_tokenizer.graph_tokenizer import hetero_graph_tokenize
from graph_tokenizer.build_input import build_input
from graph_action_agent.agent import GraphActionAgent
from utils.graph_export import export_graph_artifacts
from colorama import Fore, Style

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent

def resolve_runtime_path(value, base_dir=SCRIPT_DIR):
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path


GRAPH_OUTPUT_DIR = resolve_runtime_path(os.environ.get("GRAPH_OUTPUT_DIR", "outputs/graphs"))

def read_user_instruction(source):
    source_path = Path(source).expanduser()
    candidate_paths = [source_path]
    if not source_path.is_absolute():
        candidate_paths.extend([
            Path.cwd() / source_path,
            SCRIPT_DIR / source_path,
            REPO_DIR / source_path,
        ])

    for candidate in candidate_paths:
        if candidate.is_file():
            with open(candidate, 'r', encoding='utf-8') as file:
                return file.read().strip()

    if os.path.isfile(source):
        with open(source, 'r', encoding='utf-8') as file:
            return file.read().strip()

    return source

def main():
    graph_action_agent = GraphActionAgent()

    while True:
        user_input = input("Please enter a user instruction or file path (or type 'exit' to quit): ")
        if user_input.lower() == 'exit':
            break

        user_instruction = read_user_instruction(user_input)

        task_plan = task_planning_agent.invoke({"input": user_instruction})
        print(Fore.GREEN + "TASK PLANNING AGENT: " + str(task_plan) + Style.RESET_ALL)

        graph_generation_response = graph_generation_agent.invoke(task_plan)
        print(Fore.BLUE + "GRAPH GENERATION AGENT: " + str(graph_generation_response) + Style.RESET_ALL)

        grounded_graph = mem_store.mget(["pyg_graph"])[0]
        print(Fore.YELLOW + "GROUNDED GRAPH: " + str(grounded_graph) + Style.RESET_ALL)
        graph_artifacts = export_graph_artifacts(grounded_graph, GRAPH_OUTPUT_DIR)
        print(
            Fore.YELLOW
            + "GRAPH VIEW: "
            + f"{graph_artifacts['html']} "
            + f"({graph_artifacts['node_count']} nodes, {graph_artifacts['edge_count']} edges)"
            + Style.RESET_ALL
        )
        print(Fore.YELLOW + "GRAPH JSON: " + graph_artifacts["json"] + Style.RESET_ALL)

        print(Fore.YELLOW + "GRAPH TOKENIZING... " + Style.RESET_ALL)
        grounded_graph_with_emb_gnn = hetero_graph_tokenize(grounded_graph)
        
        print(Fore.RED + "INVOKING GRAPH ACTION AGENT... " + Style.RESET_ALL)
        task_type = task_plan.get("task_type", "generative")
        action_response = graph_action_agent.invoke(user_instruction, grounded_graph_with_emb_gnn, task_type)
        print(Fore.RED + "GRAPH ACTION AGENT: " + str(action_response) + Style.RESET_ALL)

if __name__ == "__main__":
    main()

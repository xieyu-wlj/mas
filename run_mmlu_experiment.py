"""
MMLU Experiment Runner
Tests 4 specific agents (Mathematician, Engineer, Philosopher, Artist) on MMLU dataset.
"""

import sys
import os
import json
import time
from pathlib import Path
from datetime import datetime
try:
    from tqdm import tqdm
except ImportError:
    # Fallback to simple iterator wrapper
    def tqdm(iterable, desc=None):
        if desc:
            print(desc)
        return iterable

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from core.llm_provider import LLMProvider
from config import Settings
from core.graph_environment import GraphEnvironment
from datasets.mmlu_loader import MMLUDataset
from agents.personas import Mathematician, CodeEngineer, Philosopher, Artist

def format_question(item):
    return f"""Question: {item['question']}

Options:
A: {item['options']['A']}
B: {item['options']['B']}
C: {item['options']['C']}
D: {item['options']['D']}

Please analyze the question and provide the correct option (A, B, C, or D)."""

def main():
    # Force UTF-8 encoding for Windows console to prevent crashes
    if sys.platform.startswith('win'):
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except AttributeError:
            pass
            
    # 1. Load Settings
    settings = Settings()
    if not settings.validate():
        print("Configuration validation failed.")
        return

    # 2. Initialize LLM Provider
    try:
        model_arg = settings.dashscope_model if settings.llm_backend == "dashscope" else settings.local_model_path
        llm_provider = LLMProvider(
            backend=settings.llm_backend,
            api_keys=settings.api_keys,
            model=model_arg,
            temperature=settings.temperature,
            max_tokens=settings.max_tokens,
            device=settings.device
        )
    except Exception as e:
        print(f"Failed to initialize LLM: {e}")
        return

    # 3. Load Dataset
    # Assuming MMLU data is in mas_ex/datasets/data
    data_dir = project_root / "datasets" / "data"
    if not data_dir.exists():
        print(f"Data directory not found: {data_dir}")
        return
        
    loader = MMLUDataset(str(data_dir))
    
    print(f"Loading MMLU 'dev' split...")
    dataset = loader.load(split="dev") 
    print(f"Loaded {len(dataset)} questions total.")
    
    # Limit samples if specified in settings
    if settings.max_samples and settings.max_samples < len(dataset):
        dataset = dataset[:settings.max_samples]
        print(f"Limiting to {len(dataset)} samples.")

    # 4. Prepare Output
    output_dir = project_root / "outputs"
    output_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = output_dir / f"mmlu_experiment_dag_{timestamp}.jsonl"
    print(f"Results will be saved to: {output_file}")

    # 5. Experiment Loop
    with open(output_file, 'w', encoding='utf-8') as f_out:
        for idx, item in enumerate(tqdm(dataset, desc="Running DAG Experiment")):
            prompt = format_question(item)
            
            # --- Initialize Graph Environment ---
            env = GraphEnvironment(name=f"MMLU_DAG_{idx}")
            
            # Instantiate agents afresh for each question to avoid memory pollution between questions
            # But within a question, they share the DAG history
            agents = [
                Mathematician(llm_provider),
                CodeEngineer(llm_provider),
                Philosopher(llm_provider),
                Artist(llm_provider)
            ]
            
            agent_map = {a.profile['name']: a for a in agents}
            agent_names = [a.profile['name'] for a in agents]
            
            # Register agents
            for agent in agents:
                env.register_agent(agent)
                # Pre-load the question into everyone's memory so they know the context
                # before they receive any peer comments.
                # Since GraphEnvironment.execute() triggers the 'initial_agents' with the input,
                # we want to make sure EVERYONE has the question context.
                # However, GraphEnvironment.execute will send 'initial_input' to agents with in-degree 0.
                # In a fully connected upper triangular DAG, only the first agent has in_degree 0.
                # Others will receive messages from predecessors.
                # To ensure they all know the QUESTION, we can manually inject it or embed it in the prompt.
                # Here we inject it as a user message to all.
                agent.memory.append({"role": "user", "content": f"Task Context:\n{prompt}"})

            # --- Build Fully Connected Upper Triangular DAG ---
            # Order: Mat -> Eng -> Phi -> Art (as defined in agents list)
            # Mat connects to Eng, Phi, Art
            # Eng connects to Phi, Art
            # Phi connects to Art
            for i in range(len(agent_names)):
                for j in range(i + 1, len(agent_names)):
                    sender = agent_names[i]
                    receiver = agent_names[j]
                    env.add_edge(sender, receiver)
            
            # --- Execute DAG ---
            # The execution starts with the node(s) with in-degree 0 (Mathematician).
            # The 'initial_input' in execute() is sent to them.
            # We can use a trigger message like "Please start your analysis." since they already have the context.
            try:
                final_outputs = env.execute(initial_input="Please analyze the problem above and provide your answer.")
                
                # Combine results
                record = {
                    "question": item['question'],
                    "subject": item['subject'],
                    "ground_truth": item['answer'],
                    "agent_outputs": final_outputs
                }
                
                f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
                f_out.flush()
                
            except Exception as e:
                print(f"Error executing DAG for Q {idx}: {e}")
                import traceback
                traceback.print_exc()

    print("\nExperiment completed.")

if __name__ == "__main__":
    main()

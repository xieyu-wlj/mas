"""
Batch Evaluation Script
批量执行 GSM8K 推理评估并保存日志 (基于 DAG 通讯矩阵)
"""

import sys
import os
import json
import time
import logging
from pathlib import Path
from datetime import datetime
from tqdm import tqdm

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from core import LLMProvider, GraphEnvironment
from agents import SolverAgent, ReviewerAgent
from data import GSM8KLoader, AnswerEvaluator
from config import Settings

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("Evaluate")

import argparse

def main():
    # 0. 解析命令行参数
    parser = argparse.ArgumentParser(description="Batch Evaluation Script")
    parser.add_argument("--max_samples", type=int, default=None, help="最大样本数 (覆盖配置)")
    args = parser.parse_args()

    # 1. 加载配置
    settings = Settings()
    if not settings.validate():
        logger.error("配置验证失败")
        return

    # 命令行参数覆盖配置
    if args.max_samples is not None:
        settings.max_samples = args.max_samples
        print(f"[Run] 使用命令行参数: max_samples={settings.max_samples}")

    # 2. 准备输出目录
    output_dir = project_root / "outputs"
    output_dir.mkdir(exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = output_dir / f"evaluation_dag_{timestamp}.jsonl"
    logger.info(f"结果将保存至: {output_file}")

    # 3. 加载数据集
    loader = GSM8KLoader()
    try:
        if settings.dataset_path:
            logger.info(f"从文件加载数据集: {settings.dataset_path}")
            loader.load_from_jsonl(settings.dataset_path, max_samples=settings.max_samples)
        else:
            logger.info("从 HuggingFace 加载数据集")
            loader.load_from_huggingface(split="test", max_samples=settings.max_samples)
    except Exception as e:
        logger.error(f"数据加载失败: {e}")
        # 如果不是正式跑大量数据，可以使用模拟数据测试脚本逻辑
        if settings.max_samples and settings.max_samples <= 5:
             logger.warning("使用 Fallback 示例数据进行测试...")
             loader.data = [{
                "question": "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning...",
                "answer": "#### 18",
                "index": 0
            }]
        else:
            return

    if not loader.data:
        logger.error("没有加载到数据")
        return

    # 4. 初始化 LLM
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
        logger.error(f"LLM 初始化失败: {e}")
        return

    evaluator = AnswerEvaluator()
    
    # 统计变量
    total_samples = len(loader.data)
    correct_count = 0
    
    logger.info(f"开始评估 (DAG 模式)，共 {total_samples} 个样本...")
    
    # 5. 评估循环
    with open(output_file, 'w', encoding='utf-8') as f_out:
        pbar = tqdm(loader.data, desc="Processing")
        
        for sample in pbar:
            try:
                # === 创建 DAG 环境 ===
                env = GraphEnvironment(name=f"DAG_Env_{sample['index']}")
                
                # --- 动态创建及注册 Agents ---
                solvers = []
                for i in range(settings.num_solvers):
                    name = f"Solver_{i+1}"
                    agent = SolverAgent(llm_provider, name=name)
                    env.register_agent(agent)
                    solvers.append(agent)
                    
                reviewers = []
                for i in range(settings.num_reviewers):
                    name = f"Reviewer_{i+1}"
                    agent = ReviewerAgent(llm_provider, name=name)
                    env.register_agent(agent)
                    reviewers.append(agent)
                
                # --- 构建图结构 (DAG) ---
                # 策略: 全连接级联 (Fully Connected Cascade)
                # 顺序: [S1, S2, ..., SN, R1, ..., RM] (通常 R 只有 1 个)
                # 逻辑: 每一个节点连接到它后面所有的节点 (上三角矩阵)
                
                # 如果没有 Solver，无法运行
                if not solvers:
                    raise ValueError("至少需要一个 Solver")
                
                # 合并所有 Agent 到一个有序列表
                all_agents = solvers + reviewers
                agent_names = [a.profile['name'] for a in all_agents]
                
                # 双重循环构建上三角连接
                for i in range(len(agent_names)):
                    for j in range(i + 1, len(agent_names)):
                        sender = agent_names[i]
                        receiver = agent_names[j]
                        env.add_edge(sender, receiver)
                
                # === 执行图推理 ===
                start_time = time.time()
                
                # execute() 会返回所有 Agent 的最终输出字典
                results = env.execute(initial_input=sample['question'])
                
                end_time = time.time()
                time_cost = end_time - start_time
                
                # === 提取和评估 ===
                # 策略: 
                # 1. 如果有 Reviewer，取最后一个 Reviewer 的输出作为最终结果 (或者需要加一个 Aggregator)
                # 2. 如果只有 Solver，取第一个 Solver 的结果
                # 下面是一个简单的采纳策略: 优先取 Reviewer，否则取 Solver
                
                final_answer_text = ""
                model_solution = ""
                
                if reviewers:
                    # 取第一个 Reviewer 的结果 (简单起见)
                    last_agent_name = reviewers[0].profile['name']
                    model_solution = results.get(last_agent_name, "")
                    # 如果结果只是评审意见，可能不包含答案。
                    # 在目前的 Reviewer 实现中，review() 返回的是报告。
                    # 如果要提取答案，可能需要回溯到 Solver 的答案。
                    # 这里为了简化，我们依然评估 Solver 的答案，但记录 reviewer 的报告。
                    
                    # 取第一个 Solver 的答案用于评估
                    solver_solution = results.get(solvers[0].profile['name'], "")
                    solver_answer = solvers[0].extract_answer()
                    
                    reviewer_report = model_solution
                else:
                    # 只有 Solver
                    model_solution = results.get(solvers[0].profile['name'], "")
                    solver_answer = solvers[0].extract_answer()
                    reviewer_report = ""
                
                # === 评估 ===
                ground_truth = loader.extract_ground_truth_answer(sample['answer'])
                is_correct, _, _ = evaluator.evaluate_single(solver_answer, ground_truth)
                
                if is_correct:
                    correct_count += 1
                
                # === 记录结果 ===
                result_record = {
                    "index": sample['index'],
                    "question": sample['question'],
                    "ground_truth": ground_truth,
                    "model_answer": solver_answer,  # 提取出的数值答案
                    "final_output": model_solution, # 最终节点的完整输出
                    "is_correct": is_correct,
                    "dag_results": results,         # 所有节点的输出
                    "time_cost": time_cost,
                    "timestamp": datetime.now().isoformat()
                }
                
                f_out.write(json.dumps(result_record, ensure_ascii=False) + "\n")
                f_out.flush()
                
                current_acc = correct_count / (pbar.n + 1) * 100
                pbar.set_postfix({"Acc": f"{current_acc:.2f}%", "Last": "✓" if is_correct else "✗"})
                
            except Exception as e:
                logger.error(f"样本 {sample['index']} 处理出错: {e}")
                import traceback
                traceback.print_exc()
                error_record = {
                    "index": sample['index'],
                    "error": str(e),
                    "timestamp": datetime.now().isoformat()
                }
                f_out.write(json.dumps(error_record, ensure_ascii=False) + "\n")
                f_out.flush()

    # 6. 最终汇总
    final_acc = (correct_count / total_samples) * 100 if total_samples > 0 else 0
    summary = f"\n{'='*40}\n评估完成\n样本总数: {total_samples}\n正确数量: {correct_count}\n准确率: {final_acc:.2f}%\n日志文件: {output_file}\n{'='*40}\n"
    print(summary)
    logger.info("评估任务结束")

if __name__ == "__main__":
    main()

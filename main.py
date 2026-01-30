"""
Multi-Agent System Framework Demo
演示如何使用多智能体系统解决 GSM8K 数学问题
"""

import sys
from pathlib import Path

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from core import LLMProvider, Environment
from agents import SolverAgent, ReviewerAgent
from data import GSM8KLoader, AnswerEvaluator
from config import Settings


def main():
    """主函数: 演示完整的多智能体工作流"""
    
    print("\n" + "="*60)
    print("Multi-Agent System Framework Demo")
    print("基于阿里云 DashScope 的多智能体数学问题求解系统")
    print("="*60 + "\n")
    
    # ========== 1. 加载配置 ==========
    print("步骤 1: 加载配置")
    print("-" * 60)
    
    settings = Settings()
    if not settings.validate():
        print("\n配置验证失败，请检查设置")
        return
    
    settings.print_config()
    
    # ========== 2. 加载数据集 ==========
    print("步骤 2: 加载 GSM8K 数据集")
    print("-" * 60)
    
    loader = GSM8KLoader()
    
    try:
        if settings.dataset_path:
            loader.load_from_jsonl(settings.dataset_path, max_samples=settings.max_samples)
        else:
            loader.load_from_huggingface(split="test", max_samples=settings.max_samples)
    except Exception as e:
        print(f"数据加载失败: {e}")
        print("使用默认示例数据...")
        loader.data = [{
            "question": "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning...",
            "answer": "#### 18",
            "index": 0
        }]
    
    # 获取一个样本
    sample = loader.get_sample(0)
    print(f"\n加载样本 0:")
    print(f"问题: {sample['question']}")
    
    ground_truth = loader.extract_ground_truth_answer(sample['answer'])
    print(f"标准答案: {ground_truth}\n")
    
    # ========== 3. 初始化 LLM Provider ==========
    print("步骤 3: 初始化 LLM Provider")
    print("-" * 60)
    
    try:
        # 根据配置初始化 LLM
        # 注意: model 参数在 DashScope 模式是模型名为 "qwen-max"，在 Local 模式是路径
        model_arg = settings.dashscope_model if settings.llm_backend == "dashscope" else settings.local_model_path
        
        llm_provider = LLMProvider(
            backend=settings.llm_backend,
            api_keys=settings.api_keys,
            model=model_arg,
            temperature=settings.temperature,
            max_tokens=settings.max_tokens,
            device=settings.device
        )
        print(f"LLM Provider 已初始化 (后端: {settings.llm_backend})\n")
    except Exception as e:
        print(f"LLM 初始化失败: {e}")
        return
    
    # ========== 4. 创建及注册 Agents ==========
    print("步骤 4 & 5: 创建环境并注册 Agents")
    print("-" * 60)
    
    env = Environment(name="GSM8K Solving Environment")
    
    # 动态创建 Solver Agents
    solvers = []
    for i in range(settings.num_solvers):
        name = "Solver" if settings.num_solvers == 1 else f"Solver_{i+1}"
        agent = SolverAgent(llm_provider, name=name)
        env.register_agent(agent)
        solvers.append(agent)
        
    # 动态创建 Reviewer Agents
    reviewers = []
    for i in range(settings.num_reviewers):
        name = "Reviewer" if settings.num_reviewers == 1 else f"Reviewer_{i+1}"
        agent = ReviewerAgent(llm_provider, name=name)
        env.register_agent(agent)
        reviewers.append(agent)
        
    print(f"\n已注册 {len(solvers)} 个 Solver 和 {len(reviewers)} 个 Reviewer")
    
    # ========== 6. 执行多智能体工作流 ==========
    print("\n步骤 6: 执行多智能体工作流")
    print("-" * 60)
    
    # 简单的线性工作流: Solver 1 -> Reviewer 1 (如果存在)
    # 如果有多个 agent，这里演示第一个 solver 和第一个 reviewer 的交互
    
    solver = solvers[0]
    reviewer = reviewers[0] if reviewers else None
    
    print(f">>> {solver.profile['name']} 开始解题 <<<\n")
    
    # Solver 解题
    solution = solver.solve(sample['question'])
    print(f"\n完整解答:\n{solution}\n")
    
    solver_answer = solver.extract_answer()
    print(f"提取的答案: {solver_answer}\n")
    
    # Reviewer 审查 (如果存在)
    if reviewer:
        print(f">>> {reviewer.profile['name']} 开始审查 <<<\n")
        
        # 显式演示消息传递
        solver.send_message(reviewer.profile['name'], f"请审查我的解答: {solution}")
        env.process_messages() # 环境处理消息
        
        # Reviewer 执行审查 (在实际系统中，Reviewer 应该在收到消息时自动触发，或者通过工作流控制器)
        # 这里为了演示简单，我们手动调用 review 方法
        review_report = reviewer.review(sample['question'], solution)
        print(f"\n审查报告:\n{review_report}\n")
        
        is_approved = reviewer.is_approved()
        print(f"审查结果: {'✓ 通过' if is_approved else '✗ 未通过'}\n")
    
    # ========== 7. 评估结果 ==========
    print("步骤 7: 评估最终结果")
    print("-" * 60)
    
    evaluator = AnswerEvaluator()
    if solver_answer:
        is_correct, _, _ = evaluator.evaluate_single(solver_answer, ground_truth)
        report = evaluator.format_evaluation_report(
            sample['question'], solver_answer, ground_truth, is_correct
        )
        print(report)
    
    print("\n" + "="*60)
    print("Demo 完成!")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()

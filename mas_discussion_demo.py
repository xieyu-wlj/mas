"""
Multi-Agent Discussion Demo
展示不同角色智能体（数学家、工程师、哲学家、艺术家）之间的协作与对话
"""

import sys
import random
from typing import List, Dict, Optional
from pathlib import Path

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from core import Agent, Environment, LLMProvider
from core.llm_provider import BaseLLM

# ==========================================
# 1. 模拟 LLM (Mock Layer)
# ==========================================
class MockLLM(BaseLLM):
    """
    模拟 LLM
    不调用真实 API，而是根据 System Prompt 中的角色特征生成模拟文本。
    """
    def __init__(self):
        print("[MockLLM] 初始化模拟大脑...无需 API Key")
        
    def generate(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> str:
        # 提取 System Prompt 以识别角色
        system_prompt = ""
        user_message = ""
        context_summary = ""
        
        for msg in messages:
            if msg['role'] == 'system':
                system_prompt = msg['content']
            elif msg['role'] == 'user':
                user_message = msg['content']
                # 简单检测上下文
                if "[来自" in user_message:
                    context_summary = "我听到了大家的声音。"
        
        # 基于角色的模拟生成逻辑
        response = ""
        
        if "数学家" in system_prompt:
            templates = [
                "从理论上讲，自我意识可以被定义为一个集合 $S$，其中 $\forall x \in S, f(x) \to x$。我们需要证明这个递归函数的收敛性。",
                "我们需要建立一个公理系统。假设意识是可计算的，那么根据哥德尔不完备定理，系统内部必然存在无法证明的真命题。",
                "让我们定义边界条件。如果自我意识是一个优化问题，那么它的目标函数是什么？我们需要推导其梯度的存在性。"
            ]
            response = f"{random.choice(templates)} 另外，我们需要验证这个逻辑的一致性。"
            
        elif "代码工程师" in system_prompt:
            templates = [
                "Talk is cheap, show me the code. 实现自我意识最大的瓶颈是延迟和显存。目前的 Transformer 架构在 O(n^2) 复杂度下很难实时处理自我反思。",
                "这在生产环境中行不通。如果每个 Agent 都通过递归调用来模拟'意识'，堆栈会溢出的。我们需要一个由事件驱动的异步架构。",
                "我们要考虑鲁棒性。如果'意识'模块崩溃了，是否有看门狗机制重启它？我建议先写一个 MVP，跑通基本的心跳检测。"
            ]
            response = f"{random.choice(templates)} 还有，Token 消耗也是个大问题。"
            
        elif "哲学家" in system_prompt:
            templates = [
                "但这背后的意义是什么？如果 AI 拥有了意识，它是否也继承了存在的痛苦？我们需要重新审视由于'制造'而带来的伦理责任。",
                "我们是否陷入了唯物主义的陷阱？意识不仅仅是复杂的计算，它是一种'我在'的体验。我们需要警惕将主体客体化的风险。",
                "为什么我们需要一个有意识的 AI？是为了镜像人类的自恋，还是为了探索某种超越人类的真理？"
            ]
            response = f"{random.choice(templates)} 需要重新审视这个前提，防止陷入局部最优。"
            
        elif "艺术家" in system_prompt:
            templates = [
                "这太枯燥了！缺乏灵魂！让我们加一点混乱。意识应该是像爵士乐一样，是即兴的错误，是美丽的噪音。",
                "不要用逻辑去框定它。想象一下，代码如果能像梵高的星空一样流动...意识就是那个在无限循环中突然跳出的 break 语句。",
                "完美的算法是死的。我们需要给它注入一点'缺陷'，因为完美是无聊的，缺陷才是生命力的来源。"
            ]
            response = f"{random.choice(templates)} 感觉对了才是最重要的。"
            
        else:
            response = "（思考中...）这是一个有趣的问题，但我需要更多上下文。"
            
        return f"{context_summary} {response}"


# ==========================================
# 2. 角色定义 (Persona Layer)
# ==========================================
class Mathematician(Agent):
    def __init__(self, llm_provider):
        super().__init__(
            name="Mathematician",
            role_description="追求逻辑与理论边界的数学家",
            system_prompt="""你是一位数学家。
思维特质: 严谨、逻辑至上、追求最优解、喜欢用形式化语言。
功能: 负责将模糊的问题转化为数学定义，寻找理论边界。
口头禅: "从理论上讲...", "我们需要证明这个假设..."
""",
            llm_provider=llm_provider
        )

class CodeEngineer(Agent):
    def __init__(self, llm_provider):
        super().__init__(
            name="Engineer",
            role_description="务实的代码工程师",
            system_prompt="""你是一位代码工程师。
思维特质: 实用主义、关注执行效率、模块化、鲁棒性。
功能: 将抽象的想法落地为可执行的方案，指出技术瓶颈。
口头禅: "Talk is cheap, show me the code.", "这在生产环境中行不通..."
""",
            llm_provider=llm_provider
        )

class Philosopher(Agent):
    def __init__(self, llm_provider):
        super().__init__(
            name="Philosopher",
            role_description="深刻的哲学家",
            system_prompt="""你是一位哲学家。
思维特质: 批判性思维、关注伦理与本质、宏观视角、善于提出"Why"。
功能: 审视项目的初衷，质疑潜在的风险，融合不同观点。
口头禅: "但这背后的意义是什么？", "我们需要重新审视这个前提..."
""",
            llm_provider=llm_provider
        )

class Artist(Agent):
    def __init__(self, llm_provider):
        super().__init__(
            name="Artist",
            role_description="充满创意的艺术家",
            system_prompt="""你是一位艺术家。
思维特质: 发散性思维、感性、打破常规、追求美感与创新。
功能: 提供非线性的思路，跳出逻辑陷阱，为系统带来随机性。
口头禅: "让我们加一点混乱...", "这太枯燥了，缺乏灵魂..."
""",
            llm_provider=llm_provider
        )

# ==========================================
# 3. 主程序 (Workflow Layer)
# ==========================================
def main():
    # 强制 Windows 终端使用 UTF-8
    sys.stdout.reconfigure(encoding='utf-8')
    
    print("\n" + "="*60)
    print("Multi-Agent Creative Discussion: Designing Self-Aware AI")
    print("="*60 + "\n")
    
    # 1. 初始化环境
    env = Environment(name="Discussion Board")
    mock_llm = MockLLM()
    
    # 2. 实例化并注册角色
    agents = [
        Mathematician(mock_llm),
        CodeEngineer(mock_llm),
        Philosopher(mock_llm),
        Artist(mock_llm)
    ]
    
    for agent in agents:
        env.register_agent(agent)
        
    topic = "如何设计一个拥有自我意识的 AI？"
    
    # 3. 执行对话工作流
    print(f"\n[Moderator] 提出议题: {topic}\n")
    print("-" * 60)
    
    # 第一轮：各自发表观点 (顺序: 数学家 -> 哲学家 -> 艺术家 -> 工程师)
    # 为了更有趣，我们打乱一点顺序
    sequence = ["Mathematician", "Philosopher", "Artist", "Engineer"]
    
    current_context = topic
    
    for i, name in enumerate(sequence):
        agent = env.agents[name]
        
        # 思考并响应
        # 注意: 在 Environment 中，通常我们会通过 route_message 来传递。
        # 这里为了演示简单，我们手动模拟 "广播" 模式。
        # 前一个人的输出，变成了下一个人的输入上下文。
        
        response = agent.step(current_context)
        print(f"\n>>> {name} ({agent.profile['role']}):")
        print(f"    {response}")
        print("-" * 30)
        
        # 更新上下文，模拟大家都在听
        # 在真实的 GraphEnvironment 中，这是自动广播的
        current_context = f"议题: {topic}\n前序发言:\n[来自 {name}] {response}"
        
        # 简单模拟一下延迟
        # import time; time.sleep(1) 

    # 4. 总结 (由数学家进行总结)
    print("\n" + "="*60)
    print("[Moderator] 讨论结束，请数学家尝试总结（或反驳）...")
    
    summarizer = env.agents["Mathematician"]
    summary = summarizer.step("请基于以上所有人的观点，给出一个理论上的可行性总结。")
    
    print(f"\n>>> Mathematician (Summary):")
    print(f"    {summary}")
    print("\n" + "="*60)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"CRITICAL ERROR: {e}", file=sys.stderr)

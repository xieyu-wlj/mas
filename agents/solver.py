"""
Solver Agent: 负责解决数学问题的 Agent
专门用于 GSM8K 等数学推理任务
"""

from typing import Optional
from core.agent import Agent
from core.llm_provider import LLMProvider


class SolverAgent(Agent):
    """
    解题 Agent
    
    功能:
    - 接收数学问题
    - 进行逐步推理
    - 输出最终数值答案
    """
    
    def __init__(self, llm_provider: LLMProvider, name: str = "Solver"):
        """
        初始化 Solver Agent
        
        Args:
            llm_provider: LLM 提供者
            name: Agent 名称
        """
        role_description = "数学问题解决者"
        
        # 定义系统提示词
        system_prompt = """你是一个专业的数学问题解决专家。

你的任务是:
1. 仔细阅读数学问题
2. 审阅上下文中的其他智能体(如果存在)的推理过程。
   - 如果之前的思路正确，请基于他们的成果继续完善。
   - 如果之前的思路有误，请明确指出错误并提供正确的推理。
3. 进行逐步推理，展示详细的计算过程
4. 在最后一行用 "#### " 开头给出最终数值答案

示例格式:
问题: 一个苹果 3 元，买 5 个需要多少钱？

上下文(示例):
[来自 Solver_1] 每个苹果 2 元... (此处有误)

推理过程:
- 之前的 Solver_1 认为苹果是 2 元，但题目说是 3 元，这是错误的。
- 每个苹果的价格是 3 元
- 需要买 5 个苹果
- 总价 = 3 × 5 = 15 元

#### 15

重要规则:
- 必须展示完整的推理步骤
- 必须关注上下文信息，进行修正或继承
- 最终答案必须是一个数字
- 使用 "#### " 标记最终答案
- 保持推理过程清晰、准确
"""
        
        super().__init__(
            name=name,
            role_description=role_description,
            system_prompt=system_prompt,
            llm_provider=llm_provider
        )
    
    def solve(self, problem: str) -> str:
        """
        解决数学问题
        
        Args:
            problem: 问题描述
        
        Returns:
            包含推理过程和答案的完整响应
        """
        print(f"\n[{self.profile['name']}] 开始解题...")
        print(f"问题: {problem}\n")
        
        response = self.step(problem)
        return response
    
    def extract_answer(self, response: Optional[str] = None) -> Optional[str]:
        """
        从响应中提取最终答案
        
        Args:
            response: 响应内容 (如果为 None，使用最后一次响应)
        
        Returns:
            提取的答案 (数字字符串)，如果未找到返回 None
        """
        if response is None:
            response = self.get_last_response()
        
        if response is None:
            return None
        
        # 查找 "#### " 标记
        if "####" in response:
            lines = response.split("\n")
            for line in lines:
                if line.strip().startswith("####"):
                    # 提取数字
                    answer = line.replace("####", "").strip()
                    # 移除逗号等格式符号
                    answer = answer.replace(",", "").replace(" ", "")
                    return answer
        
        return None

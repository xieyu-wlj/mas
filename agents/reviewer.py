"""
Reviewer Agent: 负责审查和验证解答的 Agent
"""

from typing import Optional
from core.agent import Agent
from core.llm_provider import LLMProvider


class ReviewerAgent(Agent):
    """
    审查 Agent
    
    功能:
    - 接收问题和解答
    - 检查推理逻辑
    - 验证答案正确性
    - 提供反馈或批准
    """
    
    def __init__(self, llm_provider: LLMProvider, name: str = "Reviewer"):
        """
        初始化 Reviewer Agent
        
        Args:
            llm_provider: LLM 提供者
            name: Agent 名称
        """
        role_description = "解答审查者"
        
        # 定义系统提示词
        system_prompt = """你是一个严谨的数学解答审查专家。

你的任务是:
1. 仔细检查给定的问题和解答
2. 验证推理过程的逻辑性和正确性
3. 检查计算步骤是否准确
4. 判断最终答案是否正确

审查格式:
1. **推理检查**: 分析推理步骤是否合理
2. **计算验证**: 检查每一步计算是否正确
3. **答案确认**: 确认最终答案
4. **审查结论**: 给出 "通过" 或 "不通过" 的结论

如果发现错误:
- 明确指出错误所在
- 解释正确的做法
- 给出正确答案

如果解答正确:
- 确认推理过程清晰
- 确认答案正确
- 给出 "审查通过" 的结论
"""
        
        super().__init__(
            name=name,
            role_description=role_description,
            system_prompt=system_prompt,
            llm_provider=llm_provider
        )
    
    def review(self, problem: str, solution: str) -> str:
        """
        审查解答
        
        Args:
            problem: 原始问题
            solution: 解答内容
        
        Returns:
            审查报告
        """
        print(f"\n[{self.profile['name']}] 开始审查解答...")
        
        review_request = f"""请审查以下数学问题的解答:

问题:
{problem}

解答:
{solution}

请给出详细的审查报告。
"""
        
        response = self.step(review_request)
        return response
    
    def is_approved(self, review_response: Optional[str] = None) -> bool:
        """
        判断审查是否通过
        
        Args:
            review_response: 审查响应 (如果为 None，使用最后一次响应)
        
        Returns:
            True 如果审查通过，否则 False
        """
        if review_response is None:
            review_response = self.get_last_response()
        
        if review_response is None:
            return False
        
        # 简单的关键词匹配
        approval_keywords = ["审查通过", "通过", "正确", "approved", "correct"]
        rejection_keywords = ["不通过", "错误", "有误", "rejected", "incorrect"]
        
        response_lower = review_response.lower()
        
        # 检查是否包含拒绝关键词
        for keyword in rejection_keywords:
            if keyword in response_lower:
                return False
        
        # 检查是否包含批准关键词
        for keyword in approval_keywords:
            if keyword in response_lower:
                return True
        
        # 默认返回 False (保守策略)
        return False

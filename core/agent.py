"""
Agent Base Class: 多智能体系统的基础 Agent 类
定义了 Agent 的通用接口和行为
"""

from typing import Dict, List, Optional, Any
from .llm_provider import LLMProvider


class Agent:
    """
    Agent 基类
    
    核心组件:
    - profile: 角色配置 (名称、描述、系统提示词)
    - memory: 对话历史记录
    - llm_provider: LLM 提供者
    - environment: 所属环境 (用于消息传递)
    """
    
    def __init__(
        self,
        name: str,
        role_description: str,
        system_prompt: str,
        llm_provider: LLMProvider,
        environment: Optional[Any] = None
    ):
        """
        初始化 Agent
        
        Args:
            name: Agent 名称 (唯一标识符)
            role_description: 角色描述
            system_prompt: 系统提示词 (定义 Agent 行为)
            llm_provider: LLM 提供者实例
            environment: 环境控制器 (用于消息传递)
        """
        self.profile = {
            "name": name,
            "role": role_description,
            "system_prompt": system_prompt
        }
        self.memory: List[Dict[str, str]] = []  # 对话历史
        self.llm_provider = llm_provider
        self.environment = environment
        
        print(f"[Agent] 创建 Agent: {name} ({role_description})")
    
    def set_environment(self, environment: Any):
        """设置 Agent 所属的环境"""
        self.environment = environment
    
    def receive_message(self, sender: str, content: str):
        """
        接收来自其他 Agent 或环境的消息
        
        Args:
            sender: 发送者名称
            content: 消息内容
        """
        message = {
            "role": "user",
            "content": f"[来自 {sender}] {content}"
        }
        self.memory.append(message)
        print(f"[{self.profile['name']}] 收到消息 <- {sender}: {content[:50]}...")
    
    def send_message(self, receiver: str, content: str):
        """
        发送消息给其他 Agent
        
        Args:
            receiver: 接收者名称
            content: 消息内容
        """
        if self.environment is None:
            raise RuntimeError(f"Agent {self.profile['name']} 未注册到环境中")
        
        print(f"[{self.profile['name']}] 发送消息 -> {receiver}: {content[:50]}...")
        self.environment.route_message(
            sender=self.profile['name'],
            receiver=receiver,
            content=content
        )
    
    def broadcast_message(self, content: str):
        """
        广播消息给所有其他 Agent
        
        Args:
            content: 消息内容
        """
        if self.environment is None:
            raise RuntimeError(f"Agent {self.profile['name']} 未注册到环境中")
        
        print(f"[{self.profile['name']}] 广播消息: {content[:50]}...")
        self.environment.broadcast_message(
            sender=self.profile['name'],
            content=content
        )
    
    def step(self, input_message: Optional[str] = None) -> str:
        """
        执行一步推理
        
        Args:
            input_message: 可选的输入消息 (如果提供，会添加到 memory)
        
        Returns:
            Agent 的响应内容
        """
        # 如果有新的输入消息，添加到 memory
        if input_message:
            self.memory.append({
                "role": "user",
                "content": input_message
            })
        
        # 构建完整的消息列表 (系统提示词 + 历史记录)
        messages = [
            {"role": "system", "content": self.profile['system_prompt']}
        ] + self.memory
        
        # 调用 LLM 生成响应
        print(f"[{self.profile['name']}] 正在思考...")
        response = self.llm_provider.generate(messages)
        
        # 将响应添加到 memory
        self.memory.append({
            "role": "assistant",
            "content": response
        })
        
        print(f"[{self.profile['name']}] 响应: {response[:100]}...")
        return response
    
    def reset_memory(self):
        """清空对话历史"""
        self.memory = []
        print(f"[{self.profile['name']}] 记忆已清空")
    
    def get_last_response(self) -> Optional[str]:
        """获取最后一次响应"""
        for msg in reversed(self.memory):
            if msg["role"] == "assistant":
                return msg["content"]
        return None
    
    def __repr__(self):
        return f"Agent(name={self.profile['name']}, role={self.profile['role']})"

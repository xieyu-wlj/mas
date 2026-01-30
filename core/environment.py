"""
Environment: 多智能体系统的环境控制器
负责管理 Agent 注册、消息路由和工作流编排
"""

from typing import Dict, List, Optional, Callable, Any
from collections import deque


class Environment:
    """
    环境控制器
    
    功能:
    - Agent 注册与管理
    - 消息队列与路由
    - 工作流执行编排
    - 事件日志记录
    """
    
    def __init__(self, name: str = "MAS Environment"):
        """
        初始化环境
        
        Args:
            name: 环境名称
        """
        self.name = name
        self.agents: Dict[str, Any] = {}  # Agent 名称 -> Agent 实例
        self.message_queue: deque = deque()  # 消息队列
        self.event_log: List[Dict] = []  # 事件日志
        
        print(f"[Environment] 创建环境: {name}")
    
    def register_agent(self, agent: Any):
        """
        注册 Agent 到环境
        
        Args:
            agent: Agent 实例
        """
        agent_name = agent.profile['name']
        if agent_name in self.agents:
            raise ValueError(f"Agent {agent_name} 已存在")
        
        self.agents[agent_name] = agent
        agent.set_environment(self)
        
        self._log_event("agent_registered", {"agent": agent_name})
        print(f"[Environment] 注册 Agent: {agent_name}")
    
    def unregister_agent(self, agent_name: str):
        """
        从环境中移除 Agent
        
        Args:
            agent_name: Agent 名称
        """
        if agent_name in self.agents:
            del self.agents[agent_name]
            self._log_event("agent_unregistered", {"agent": agent_name})
            print(f"[Environment] 移除 Agent: {agent_name}")
    
    def route_message(self, sender: str, receiver: str, content: str):
        """
        路由消息从一个 Agent 到另一个 Agent
        
        Args:
            sender: 发送者名称
            receiver: 接收者名称
            content: 消息内容
        """
        if receiver not in self.agents:
            raise ValueError(f"接收者 {receiver} 不存在")
        
        # 添加消息到队列
        message = {
            "sender": sender,
            "receiver": receiver,
            "content": content
        }
        self.message_queue.append(message)
        
        self._log_event("message_sent", message)
        print(f"[Environment] 路由消息: {sender} -> {receiver}")
    
    def broadcast_message(self, sender: str, content: str):
        """
        广播消息给所有其他 Agent
        
        Args:
            sender: 发送者名称
            content: 消息内容
        """
        for agent_name in self.agents:
            if agent_name != sender:
                self.route_message(sender, agent_name, content)
    
    def process_messages(self):
        """
        处理消息队列中的所有消息
        """
        while self.message_queue:
            message = self.message_queue.popleft()
            receiver = self.agents[message['receiver']]
            receiver.receive_message(message['sender'], message['content'])
    
    def run_workflow(
        self,
        workflow: List[Dict[str, Any]],
        initial_input: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        执行预定义的工作流
        
        Args:
            workflow: 工作流定义，格式:
                [
                    {"agent": "agent_name", "action": "step", "input": "..."},
                    {"agent": "agent_name", "action": "send", "receiver": "...", "message": "..."},
                    ...
                ]
            initial_input: 初始输入 (可选)
        
        Returns:
            工作流执行结果
        """
        print(f"\n[Environment] 开始执行工作流 (共 {len(workflow)} 步)")
        print("=" * 60)
        
        results = {}
        context = {"initial_input": initial_input}
        
        for step_idx, step in enumerate(workflow):
            print(f"\n--- 步骤 {step_idx + 1}/{len(workflow)} ---")
            
            agent_name = step.get("agent")
            action = step.get("action")
            
            if agent_name not in self.agents:
                raise ValueError(f"Agent {agent_name} 不存在")
            
            agent = self.agents[agent_name]
            
            # 执行不同的动作
            if action == "step":
                # Agent 执行推理步骤
                input_msg = step.get("input", "")
                # 支持模板变量替换
                input_msg = self._replace_variables(input_msg, context)
                response = agent.step(input_msg)
                results[f"{agent_name}_step_{step_idx}"] = response
                context[f"{agent_name}_last_response"] = response
            
            elif action == "send":
                # Agent 发送消息
                receiver = step.get("receiver")
                message = step.get("message", "")
                message = self._replace_variables(message, context)
                agent.send_message(receiver, message)
            
            elif action == "broadcast":
                # Agent 广播消息
                message = step.get("message", "")
                message = self._replace_variables(message, context)
                agent.broadcast_message(message)
            
            else:
                raise ValueError(f"未知的动作类型: {action}")
            
            # 处理消息队列
            self.process_messages()
        
        print("\n" + "=" * 60)
        print("[Environment] 工作流执行完成\n")
        
        return results
    
    def run_interactive_workflow(
        self,
        agent_sequence: List[str],
        initial_input: str,
        max_rounds: int = 5
    ) -> List[str]:
        """
        执行交互式工作流 (Agent 按顺序依次执行)
        
        Args:
            agent_sequence: Agent 名称序列
            initial_input: 初始输入
            max_rounds: 最大轮数
        
        Returns:
            每个 Agent 的响应列表
        """
        print(f"\n[Environment] 开始交互式工作流")
        print(f"Agent 序列: {' -> '.join(agent_sequence)}")
        print("=" * 60)
        
        responses = []
        current_input = initial_input
        
        for round_idx in range(max_rounds):
            print(f"\n=== 轮次 {round_idx + 1}/{max_rounds} ===")
            
            for agent_name in agent_sequence:
                if agent_name not in self.agents:
                    raise ValueError(f"Agent {agent_name} 不存在")
                
                agent = self.agents[agent_name]
                response = agent.step(current_input)
                responses.append(response)
                current_input = response  # 下一个 Agent 使用上一个的输出
            
            # 检查是否需要继续 (可以根据响应内容判断)
            # 这里简化处理，只执行一轮
            break
        
        print("\n" + "=" * 60)
        print("[Environment] 交互式工作流完成\n")
        
        return responses
    
    def _replace_variables(self, text: str, context: Dict[str, Any]) -> str:
        """
        替换文本中的变量 (格式: {variable_name})
        
        Args:
            text: 原始文本
            context: 上下文变量
        
        Returns:
            替换后的文本
        """
        for key, value in context.items():
            placeholder = f"{{{key}}}"
            if placeholder in text:
                text = text.replace(placeholder, str(value))
        return text
    
    def _log_event(self, event_type: str, data: Dict):
        """记录事件到日志"""
        event = {
            "type": event_type,
            "data": data,
            "timestamp": len(self.event_log)
        }
        self.event_log.append(event)
    
    def get_event_log(self) -> List[Dict]:
        """获取事件日志"""
        return self.event_log
    
    def reset(self):
        """重置环境 (清空所有 Agent 的记忆和消息队列)"""
        for agent in self.agents.values():
            agent.reset_memory()
        self.message_queue.clear()
        self.event_log.clear()
        print(f"[Environment] 环境已重置")
    
    def __repr__(self):
        return f"Environment(name={self.name}, agents={list(self.agents.keys())})"

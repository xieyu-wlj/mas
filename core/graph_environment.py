"""
Graph Environment: 基于有向无环图 (DAG) 的多智能体环境
实现了基于图结构的自动消息流转
"""

from typing import Dict, List, Optional, Any, Set
from collections import deque
from .environment import Environment


class GraphEnvironment(Environment):
    """
    基于图结构的环境
    
    核心功能:
    1. 维护 Agent 之间的有向连接关系 (DAG)
    2. 根据拓扑排序自动调度 Agent 执行
    3. 自动将上游 Agent 的输出传递给下游 Agent
    """
    
    def __init__(self, name: str = "DAG Environment"):
        super().__init__(name)
        # 邻接表: sender -> [receivers]
        self.adjacency_list: Dict[str, List[str]] = {}
        # 入度表: receiver -> in_degree (用于拓扑排序)
        self.in_degree: Dict[str, int] = {}
        
    def add_edge(self, from_agent: str, to_agent: str):
        """
        添加有向边 (依赖关系)
        
        Args:
            from_agent: 上游 Agent 名称
            to_agent: 下游 Agent 名称
        """
        if from_agent not in self.agents:
            raise ValueError(f"Agent {from_agent} 未注册")
        if to_agent not in self.agents:
            raise ValueError(f"Agent {to_agent} 未注册")
            
        if from_agent not in self.adjacency_list:
            self.adjacency_list[from_agent] = []
        
        # 避免重复边
        if to_agent not in self.adjacency_list[from_agent]:
            self.adjacency_list[from_agent].append(to_agent)
            
            # 更新入度
            self.in_degree[to_agent] = self.in_degree.get(to_agent, 0) + 1
            if from_agent not in self.in_degree:
                self.in_degree[from_agent] = self.in_degree.get(from_agent, 0)
            
        print(f"[GraphEnv] 添加连接: {from_agent} -> {to_agent}")

    def build_fully_connected_layers(self, layer_names: List[List[str]]):
        """
        构建全连接的分层结构
        E.g. [[S1, S2], [R1, R2]] 意味着 S1->R1, S1->R2, S2->R1, S2->R2
        
        Args:
            layer_names: 包含每一层 Agent 名称列表的列表
        """
        for i in range(len(layer_names) - 1):
            current_layer = layer_names[i]
            next_layer = layer_names[i+1]
            
            for sender in current_layer:
                for receiver in next_layer:
                    self.add_edge(sender, receiver)

    def get_topological_sort(self) -> List[str]:
        """
        获取拓扑排序 (执行顺序)
        """
        # 使用 Kahn 算法
        in_degree = self.in_degree.copy()
        queue = deque()
        
        # 找出所有入度为 0 的节点 (初始节点)
        # 注意: 需要确保所有已注册的 agent 都在 in_degree 表中有记录
        for agent_name in self.agents:
            if in_degree.get(agent_name, 0) == 0:
                queue.append(agent_name)
                
        execution_order = []
        
        while queue:
            # 为了保证确定性，可以先排序
            # queue 是 deque，不支持 sort，转 list 排序再转回
            curr_layer = sorted(list(queue))
            queue.clear()
            
            # 这一层的都可以并行执行 (逻辑上)，我们这里串行放入列表
            for u in curr_layer:
                execution_order.append(u)
                
                # 遍历邻居
                if u in self.adjacency_list:
                    for v in self.adjacency_list[u]:
                        in_degree[v] -= 1
                        if in_degree[v] == 0:
                            queue.append(v)
                            
        if len(execution_order) != len(self.agents):
            raise RuntimeError("图中存在环，无法进行拓扑排序!")
            
        return execution_order

    def execute(self, initial_input: str) -> Dict[str, str]:
        """
        执行图工作流
        
        Args:
            initial_input: 初始问题/输入
            
        Returns:
            所有 Agent 的最终输出映射 {agent_name: output}
        """
        execution_order = self.get_topological_sort()
        print(f"[GraphEnv] 执行顺序: {' -> '.join(execution_order)}")
        print("=" * 60)
        
        results = {}
        
        # 1. 初始化: 给所有入度为0的节点提供初始输入
        initial_agents = [agent for agent in self.agents if self.in_degree.get(agent, 0) == 0]
        for agent_name in initial_agents:
            # 这里的逻辑是: 初始节点直接接收用户输入
            # 为了让 Agent 知道这是初始任务，我们可以封装一下
            msg = f"任务: {initial_input}"
            self.agents[agent_name].receive_message("User", msg)
            
        # 2. 按顺序执行
        for agent_name in execution_order:
            print(f"\n>>> 调度 {agent_name} <<<")
            agent = self.agents[agent_name]
            
            # Agent 执行思考 (Step)
            # 注意: Agent 不需要输入参数，因为它已经通过 receive_message 接收了所有的上下文
            output = agent.step() 
            results[agent_name] = output
            
            # 3. 结果传播 (Forward Propagation)
            if agent_name in self.adjacency_list:
                for receiver_name in self.adjacency_list[agent_name]:
                    print(f"  └-> 传播结果给 {receiver_name}")
                    receiver = self.agents[receiver_name]
                    # 将当前 Agent 的输出作为消息发给下游
                    receiver.receive_message(agent_name, output)
                    
        print("\n" + "=" * 60)
        return results

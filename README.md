# Multi-Agent System Framework

一个基于 Python 的轻量级、模块化多智能体系统框架，使用阿里云 DashScope API 作为 LLM 后端，支持 GSM8K 等数学推理任务。

## 特性

- ✅ **模块化设计**: 高度解耦的架构，易于扩展和自定义
- ✅ **DashScope 集成**: 完整的阿里云 DashScope API 封装，支持错误重试和 Key 轮换
- ✅ **Agent 基类**: 通用的 Agent 接口，包含 profile、memory 和消息传递机制
- ✅ **环境控制器**: 灵活的工作流编排和消息路由系统
- ✅ **GSM8K 支持**: 内置数据集加载器和答案评估工具
- ✅ **详细注释**: 清晰的代码注释和文档

## 项目结构

```
mas_ex/
├── core/                   # 核心组件
│   ├── llm_provider.py    # DashScope API 封装
│   ├── agent.py           # Agent 基类
│   └── environment.py     # 环境控制器
├── agents/                # Agent 实现
│   ├── solver.py          # 解题 Agent
│   └── reviewer.py        # 审查 Agent
├── data/                  # 数据处理
│   ├── gsm8k_loader.py    # GSM8K 数据加载器
│   └── evaluator.py       # 答案评估器
├── config/                # 配置管理
│   └── settings.py        # 配置类
├── main.py               # 演示脚本
├── requirements.txt      # 依赖列表
└── README.md            # 本文件
```

## 安装

### 1. 克隆或下载项目

```bash
cd mas_ex
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 配置 API Key

创建 `.env` 文件并添加你的 DashScope API Key:

```bash
# .env 文件内容
DASHSCOPE_API_KEY=your_api_key_here

# 可选配置
DASHSCOPE_MODEL=qwen-max          # 默认模型
DASHSCOPE_TEMPERATURE=0.7         # 生成温度
DASHSCOPE_MAX_TOKENS=2000         # 最大 token 数
```

或者直接设置环境变量:

```bash
# Windows PowerShell
$env:DASHSCOPE_API_KEY="your_api_key_here"

# Linux/Mac
export DASHSCOPE_API_KEY="your_api_key_here"
```

## 快速开始

运行演示脚本:

```bash
python main.py
```

这将展示完整的多智能体工作流:
1. 加载 GSM8K 数据集
2. 创建 Solver 和 Reviewer Agent
3. Solver 解决数学问题
4. Reviewer 审查解答
8. 评估最终结果

### MMLU 实验 (多角色协作)

本项目包含一个专门用于 MMLU 数据集的实验脚本，展示了不同角色智能体（数学家、工程师、哲学家、艺术家）之间的协作。

**运行方式**:

```bash
# 限制测试样本数为 5
$env:MAX_SAMPLES="5"; python mas_ex/run_mmlu_experiment.py
```

**实验特性**:

- **全连接上三角 DAG**: 采用 `Mathematician -> Engineer -> Philosopher -> Artist` 的顺序，且每个角色都连接到其后的所有角色。
- **上下文共享**: 每个智能体在开始前都会收到完整的问题上下文。
- **结果记录**: 实验结果保存在 `outputs/mmlu_experiment_dag_*.jsonl` 中。

## 核心组件说明

### 1. LLMProvider (LLM 提供者)

封装 DashScope API 调用，提供:
- 自动重试机制
- API Key 轮换
- 错误处理

```python
from core import LLMProvider

llm = LLMProvider(
    api_keys=["your_key"],
    model="qwen-max",
    temperature=0.7
)

response = llm.generate([
    {"role": "user", "content": "你好"}
])
```

### 2. Agent (智能体基类)

定义 Agent 的通用接口:

```python
from core import Agent, LLMProvider

llm = LLMProvider(api_keys=["your_key"])

agent = Agent(
    name="MyAgent",
    role_description="助手",
    system_prompt="你是一个有帮助的助手",
    llm_provider=llm
)

response = agent.step("你好，请介绍一下自己")
```

### 3. Environment (环境控制器)

管理 Agent 交互和工作流:

```python
from core import Environment

env = Environment(name="My Environment")
env.register_agent(agent1)
env.register_agent(agent2)

# 执行工作流
workflow = [
    {"agent": "agent1", "action": "step", "input": "问题"},
    {"agent": "agent1", "action": "send", "receiver": "agent2", "message": "消息"}
]

results = env.run_workflow(workflow)
```

## 自定义 Agent

创建自定义 Agent 非常简单:

```python
from core import Agent, LLMProvider

class MyCustomAgent(Agent):
    def __init__(self, llm_provider: LLMProvider):
        system_prompt = """你的自定义系统提示词"""
        
        super().__init__(
            name="CustomAgent",
            role_description="自定义角色",
            system_prompt=system_prompt,
            llm_provider=llm_provider
        )
    
    def custom_method(self, input_data):
        # 自定义逻辑
        response = self.step(input_data)
        return response
```

## 消息传递示例

Agent 之间可以通过环境传递消息:

```python
# Agent A 发送消息给 Agent B
agent_a.send_message("AgentB", "这是一条消息")

# Agent A 广播消息给所有其他 Agent
agent_a.broadcast_message("广播消息")

# 环境处理消息队列
env.process_messages()
```

## 扩展通信拓扑

框架支持自定义通信拓扑结构:

```python
# 示例: 创建层级结构
class HierarchicalEnvironment(Environment):
    def __init__(self):
        super().__init__()
        self.hierarchy = {}  # 定义层级关系
    
    def route_message(self, sender, receiver, content):
        # 自定义路由逻辑
        if self._is_allowed(sender, receiver):
            super().route_message(sender, receiver, content)
        else:
            print(f"消息被阻止: {sender} -> {receiver}")
    
    def _is_allowed(self, sender, receiver):
        # 检查通信是否允许
        return True
```

## 依赖说明

- `dashscope>=1.14.0`: 阿里云 DashScope SDK
- `datasets>=2.14.0`: HuggingFace 数据集库 (用于加载 GSM8K)
- `python-dotenv>=1.0.0`: 环境变量管理
- `colorlog>=6.7.0`: 彩色日志 (可选)

## 高级配置

### 1. 本地模型支持 (Transformers)

本框架支持使用本地 HuggingFace 模型 (如 Qwen2.5-7B) 替代云端 API。

**前置要求**:
安装 PyTorch 和 Transformers:
```bash
pip install torch transformers accelerate
```

**配置**:
在 `.env` 或环境变量中设置:
```bash
LLM_BACKEND=local
LOCAL_MODEL_PATH=/path/to/your/model  # 本地路径
# 或者使用 ModelScope 模型 ID (会自动下载)
# LOCAL_MODEL_PATH=qwen/Qwen2.5-7B-Instruct
DEVICE=auto  # 自动选择设备 (cuda/cpu)
```

**ModelScope 支持 (魔塔社区)**:
如果安装了 `modelscope` 库，系统会自动尝试从 ModelScope 下载指定的模型 ID。这是国内用户推荐的方式。
```bash
pip install modelscope
```


### 2. 智能体数量控制

你可以通过配置控制启动多少个 Solver 和 Reviewer:

```bash
NUM_SOLVERS=2
NUM_REVIEWERS=1
```

在代码中，环境会自动为它们分配名称 (如 `Solver_1`, `Solver_2`)。

## 启动脚本

我们提供了便捷的启动脚本:

- **Windows**: 双击 `run.bat`
- **Linux/Mac**: 运行 `./run.sh`

## 常见问题

### Q: 为什么本地模型加载失败?
A: 请确保已安装 `torch` 并且显存足够加载模型。对于 7B 模型，建议至少 16GB 显存或使用量化版本。

### Q: 如何使用本地 GSM8K 数据?

A: 使用 `load_from_jsonl` 方法:

```python
loader = GSM8KLoader()
loader.load_from_jsonl("path/to/gsm8k.jsonl")
```

### Q: 如何更换 LLM 模型?

A: 在创建 LLMProvider 时指定:

```python
llm = LLMProvider(
    api_keys=["your_key"],
    model="qwen-turbo"  # 或 qwen-plus, qwen-max
)
```

### Q: 如何调试 Agent 交互?

A: 查看环境的事件日志:

```python
event_log = env.get_event_log()
for event in event_log:
    print(event)
```

## 许可证

MIT License

## 联系方式

如有问题或建议，欢迎提出 Issue。

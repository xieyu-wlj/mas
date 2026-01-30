"""
Settings: 配置管理
支持从环境变量和配置文件加载设置
"""

import os
from typing import List, Optional
from pathlib import Path


class Settings:
    """
    配置管理类
    
    支持:
    - 环境变量加载
    - .env 文件支持
    - 默认配置
    """
    
    def __init__(self):
        """初始化配置"""
        self._load_env_file()
        
        # LLM 后端配置
        self.llm_backend = os.getenv("LLM_BACKEND", "dashscope").lower()  # dashscope, local
        
        # DashScope 配置
        self.api_keys = self._get_api_keys()
        self.dashscope_model = os.getenv("DASHSCOPE_MODEL", "qwen-max")
        
        # 本地模型配置
        self.local_model_path = os.getenv("LOCAL_MODEL_PATH", "")
        self.device = os.getenv("DEVICE", "auto")
        
        # 通用生成参数
        self.temperature = float(os.getenv("TEMPERATURE", os.getenv("DASHSCOPE_TEMPERATURE", "0.7")))
        self.max_tokens = int(os.getenv("MAX_TOKENS", os.getenv("DASHSCOPE_MAX_TOKENS", "2000")))
        
        # 智能体数量配置
        self.num_solvers = int(os.getenv("NUM_SOLVERS", "1"))
        self.num_reviewers = int(os.getenv("NUM_REVIEWERS", "1"))
        
        # 数据集配置
        self.dataset_path = os.getenv("GSM8K_DATASET_PATH", None)
        self.max_samples = int(os.getenv("MAX_SAMPLES", "10"))
        
        # 日志配置
        self.log_level = os.getenv("LOG_LEVEL", "INFO")
    
    def _load_env_file(self):
        """加载 .env 文件"""
        try:
            from dotenv import load_dotenv
            env_path = Path(".env")
            if env_path.exists():
                load_dotenv(env_path)
                print(f"[Settings] 已加载配置文件: {env_path.absolute()}")
        except ImportError:
            pass
    
    def _get_api_keys(self) -> List[str]:
        keys_str = os.getenv("DASHSCOPE_API_KEYS", "")
        if keys_str:
            keys = [k.strip() for k in keys_str.split(",") if k.strip()]
            if keys:
                return keys
        
        single_key = os.getenv("DASHSCOPE_API_KEY", "")
        if single_key:
            return [single_key]
        
        return []
    
    def validate(self) -> bool:
        """验证配置是否有效"""
        if self.llm_backend == "dashscope":
            if not self.api_keys:
                print("[Settings] 错误: DashScope 模式需要 DASHSCOPE_API_KEY")
                return False
        elif self.llm_backend == "local":
            if not self.local_model_path:
                print("[Settings] 错误: Local 模式需要 LOCAL_MODEL_PATH")
                return False
        else:
            print(f"[Settings] 错误: 未知的后端类型 {self.llm_backend}")
            return False
            
        print(f"[Settings] 验证通过: 后端={self.llm_backend}, Solvers={self.num_solvers}, Reviewers={self.num_reviewers}")
        return True
    
    def print_config(self):
        """打印当前配置"""
        print("\n" + "="*60)
        print("当前配置")
        print("="*60)
        print(f"LLM 后端: {self.llm_backend}")
        
        if self.llm_backend == "dashscope":
            print(f"模型: {self.dashscope_model}")
            masked_key = (self.api_keys[0][:8] + "...") if self.api_keys else "None"
            print(f"API Key: {masked_key}")
        else:
            print(f"本地模型路径: {self.local_model_path}")
            print(f"设备: {self.device}")
            
        print(f"温度: {self.temperature}")
        print(f"最大 Tokens: {self.max_tokens}")
        print("-" * 30)
        print(f"Solver 数量: {self.num_solvers}")
        print(f"Reviewer 数量: {self.num_reviewers}")
        print("="*60 + "\n")

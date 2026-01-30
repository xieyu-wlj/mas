"""
LLM Provider: 统一的 LLM 接口
支持阿里云 DashScope API 和本地 Transformers 模型
"""

import time
import random
from abc import ABC, abstractmethod
from typing import List, Dict, Optional, Any
import os

try:
    import dashscope
    from dashscope import Generation
except ImportError:
    dashscope = None

try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers import GenerationConfig
except ImportError:
    torch = None


class BaseLLM(ABC):
    """LLM 抽象基类"""
    
    @abstractmethod
    def generate(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> str:
        """生成文本响应"""
        pass
    
    def generate_with_system_prompt(
        self,
        system_prompt: str,
        user_message: str,
        **kwargs
    ) -> str:
        """使用系统提示词生成响应"""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ]
        return self.generate(messages, **kwargs)


class DashScopeLLM(BaseLLM):
    """
    阿里云 DashScope LLM 提供者
    """
    
    def __init__(
        self,
        api_keys: List[str],
        model: str = "qwen-max",
        temperature: float = 0.7,
        max_tokens: int = 2000,
        max_retries: int = 3,
        retry_delay: float = 1.0
    ):
        if not dashscope:
            raise ImportError("请安装 dashscope: pip install dashscope")
            
        if not api_keys:
            raise ValueError("DashScope 需要提供 API Key")
        
        self.api_keys = api_keys
        self.current_key_index = 0
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        
        dashscope.api_key = self.api_keys[self.current_key_index]
        print(f"[LLMProvider] 初始化 DashScope 后端 ({model})")
    
    def _rotate_api_key(self):
        self.current_key_index = (self.current_key_index + 1) % len(self.api_keys)
        dashscope.api_key = self.api_keys[self.current_key_index]
        print(f"[LLMProvider] 切换到 API Key #{self.current_key_index + 1}")
    
    def generate(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> str:
        temp = temperature if temperature is not None else self.temperature
        max_tok = max_tokens if max_tokens is not None else self.max_tokens
        
        for attempt in range(self.max_retries):
            try:
                response = Generation.call(
                    model=self.model,
                    messages=messages,
                    result_format='message',
                    temperature=temp,
                    max_tokens=max_tok,
                    **kwargs
                )
                
                if response.status_code == 200:
                    return response.output.choices[0].message.content
                else:
                    error_msg = f"API 错误: {response.code} - {response.message}"
                    print(f"[LLMProvider] {error_msg}")
                    
                    if "rate limit" in response.message.lower() and len(self.api_keys) > 1:
                        self._rotate_api_key()
                    
                    if attempt < self.max_retries - 1:
                        time.sleep(self.retry_delay * (2 ** attempt))
                    else:
                        raise Exception(error_msg)
            
            except Exception as e:
                print(f"[LLMProvider] 调用异常: {str(e)}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay * (2 ** attempt))
                else:
                    raise
        
        raise Exception("LLM 调用失败")


class LocalLLM(BaseLLM):
    """
    本地 Transformers LLM 提供者
    支持 Qwen3-8B 等 HuggingFace 模型
    """
    
    def __init__(
        self,
        model_path: str,
        device: str = "auto",
        temperature: float = 0.7,
        max_tokens: int = 2000
    ):
        if not torch:
            raise ImportError("请安装 torch 和 transformers 以使用本地模型")
            
        print(f"[LLMProvider] 正在准备本地模型: {model_path}...")
        
        # 检查是否需要使用 ModelScope 下载
        # 如果路径不存在且不是 huggingface 格式 (简单启发式)，尝试 modelscope
        # 或者用户可以明确指定 modelscope
        real_model_path = model_path
        if not os.path.exists(model_path):
            try:
                import modelscope
                from modelscope import snapshot_download
                print(f"[LLMProvider] 尝试从 ModelScope 下载模型: {model_path}...")
                try:
                    real_model_path = snapshot_download(model_path)
                    print(f"[LLMProvider] 模型下载完成: {real_model_path}")
                except Exception as e:
                    print(f"[LLMProvider] ModelScope 下载失败 (可能是无效 ID 或网络问题): {e}")
                    # 如果下载失败，回退到原始路径 (可能是 HuggingFace ID)
                    print(f"[LLMProvider] 尝试作为 HuggingFace 模型 ID 加载...")
            except ImportError:
                print(f"[LLMProvider] 未安装 modelscope，尝试直接加载 (可能是本地路径或 HF ID)...")

        self.model_path = real_model_path
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path, 
                trust_remote_code=True
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                device_map=device,
                trust_remote_code=True,
                torch_dtype=torch.bfloat16
            )
            print(f"[LLMProvider] 本地模型加载完成")
        except Exception as e:
            raise RuntimeError(f"加载本地模型失败: {str(e)}")

    def generate(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> str:
        temp = temperature if temperature is not None else self.temperature
        max_tok = max_tokens if max_tokens is not None else self.max_tokens
        
        # 将消息转换为模型输入格式
        # Qwen 系列通常使用 apply_chat_template
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        
        # 生成参数
        gen_kwargs = {
            "max_new_tokens": max_tok,
            "temperature": temp,
            "top_p": 0.9,
            "do_sample": temp > 0,
        }
        gen_kwargs.update(kwargs)
        
        with torch.no_grad():
            generated_ids = self.model.generate(
                model_inputs.input_ids,
                **gen_kwargs
            )
        
        # 移除输入部分的 ids
        generated_ids = [
            output_ids[len(input_ids):] 
            for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        
        response = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return response


# 为了兼容性，保留 LLMProvider 作为别名或工厂函数
# 但由于之前的代码直接使用了 LLMProvider 类，我们需要做一个兼容层
class LLMProvider(BaseLLM):
    """
    LLMProvider 代理类/工厂
    根据配置动态选择后端
    """
    def __init__(
        self,
        # 混合参数
        api_keys: List[str] = None,
        model: str = "qwen-max",  # 这个既可以是 DashScope model 也可以是 Local path
        temperature: float = 0.7,
        max_tokens: int = 2000,
        backend: str = "dashscope",  # dashscope 或 local
        device: str = "auto",
        **kwargs
    ):
        self.backend = backend.lower()
        self._provider: BaseLLM = None
        
        if self.backend == "dashscope":
            self._provider = DashScopeLLM(
                api_keys=api_keys,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs
            )
        elif self.backend == "local":
            self._provider = LocalLLM(
                model_path=model,  # 本地模式下 model 参数被视为路径
                device=device,
                temperature=temperature,
                max_tokens=max_tokens
            )
        else:
            raise ValueError(f"不支持的后端: {backend}")
            
    def generate(self, *args, **kwargs):
        return self._provider.generate(*args, **kwargs)
    
    def generate_with_system_prompt(self, *args, **kwargs):
        return self._provider.generate_with_system_prompt(*args, **kwargs)

"""
GSM8K Loader: 加载 GSM8K 数据集
支持 HuggingFace 和本地 JSONL 格式
"""

import json
from typing import List, Dict, Optional
from pathlib import Path


class GSM8KLoader:
    """
    GSM8K 数据集加载器
    
    支持:
    - HuggingFace datasets 库
    - 本地 JSONL 文件
    """
    
    def __init__(self):
        """初始化加载器"""
        self.data: List[Dict] = []
    
    def load_from_huggingface(
        self,
        split: str = "test",
        max_samples: Optional[int] = None
    ) -> List[Dict]:
        """
        从 HuggingFace 加载 GSM8K 数据集
        
        Args:
            split: 数据集分割 ("train" 或 "test")
            max_samples: 最大样本数 (None 表示加载全部)
        
        Returns:
            数据样本列表
        """
        try:
            from datasets import load_dataset
            
            print(f"[GSM8KLoader] 从 HuggingFace 加载 GSM8K ({split})...")
            dataset = load_dataset("gsm8k", "main", split=split)
            
            # 转换为标准格式
            self.data = []
            for idx, item in enumerate(dataset):
                if max_samples and idx >= max_samples:
                    break
                
                self.data.append({
                    "question": item["question"],
                    "answer": item["answer"],
                    "index": idx
                })
            
            print(f"[GSM8KLoader] 成功加载 {len(self.data)} 个样本")
            return self.data
        
        except ImportError:
            raise ImportError("请安装 datasets 库: pip install datasets")
        except Exception as e:
            raise Exception(f"加载 HuggingFace 数据集失败: {str(e)}")
    
    def load_from_jsonl(
        self,
        file_path: str,
        max_samples: Optional[int] = None
    ) -> List[Dict]:
        """
        从本地 JSONL 文件加载数据
        
        Args:
            file_path: JSONL 文件路径
            max_samples: 最大样本数
        
        Returns:
            数据样本列表
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        print(f"[GSM8KLoader] 从本地文件加载: {file_path}")
        
        self.data = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for idx, line in enumerate(f):
                if max_samples and idx >= max_samples:
                    break
                
                try:
                    item = json.loads(line.strip())
                    self.data.append({
                        "question": item.get("question", ""),
                        "answer": item.get("answer", ""),
                        "index": idx
                    })
                except json.JSONDecodeError:
                    print(f"[GSM8KLoader] 警告: 跳过无效行 {idx + 1}")
                    continue
        
        print(f"[GSM8KLoader] 成功加载 {len(self.data)} 个样本")
        return self.data
    
    def get_sample(self, index: int) -> Optional[Dict]:
        """
        获取指定索引的样本
        
        Args:
            index: 样本索引
        
        Returns:
            样本数据，如果索引无效返回 None
        """
        if 0 <= index < len(self.data):
            return self.data[index]
        return None
    
    def get_random_sample(self) -> Optional[Dict]:
        """
        获取随机样本
        
        Returns:
            随机样本数据
        """
        import random
        if self.data:
            return random.choice(self.data)
        return None
    
    def extract_ground_truth_answer(self, answer_text: str) -> str:
        """
        从 GSM8K 答案文本中提取数值答案
        
        GSM8K 格式: "推理过程\n#### 答案"
        
        Args:
            answer_text: 完整答案文本
        
        Returns:
            数值答案字符串
        """
        if "####" in answer_text:
            # 提取 #### 后面的内容
            parts = answer_text.split("####")
            if len(parts) >= 2:
                answer = parts[-1].strip()
                # 移除逗号等格式符号
                answer = answer.replace(",", "").replace(" ", "")
                return answer
        
        # 如果没有 #### 标记，返回原文本
        return answer_text.strip()
    
    def __len__(self):
        """返回数据集大小"""
        return len(self.data)
    
    def __getitem__(self, index: int):
        """支持索引访问"""
        return self.get_sample(index)

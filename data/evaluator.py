"""
Answer Evaluator: 答案提取和评估工具
"""

import re
from typing import Optional, Tuple


class AnswerEvaluator:
    """
    答案评估器
    
    功能:
    - 从文本中提取数值答案
    - 比较预测答案和标准答案
    - 计算准确率
    """
    
    @staticmethod
    def extract_number(text: str) -> Optional[float]:
        """
        从文本中提取数字
        
        Args:
            text: 输入文本
        
        Returns:
            提取的数字 (float)，如果未找到返回 None
        """
        if not text:
            return None
        
        # 移除逗号和空格
        text = text.replace(",", "").replace(" ", "")
        
        # 尝试多种模式提取数字
        patterns = [
            r'####\s*(-?\d+\.?\d*)',  # #### 标记后的数字
            r'答案[是为：:]\s*(-?\d+\.?\d*)',  # 中文答案标记
            r'answer[:\s]+(-?\d+\.?\d*)',  # 英文答案标记
            r'(-?\d+\.?\d*)\s*$',  # 文本末尾的数字
            r'(-?\d+\.?\d*)',  # 任意数字
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                try:
                    return float(match.group(1))
                except ValueError:
                    continue
        
        return None
    
    @staticmethod
    def compare_answers(
        predicted: str,
        ground_truth: str,
        tolerance: float = 1e-6
    ) -> bool:
        """
        比较预测答案和标准答案
        
        Args:
            predicted: 预测答案文本
            ground_truth: 标准答案文本
            tolerance: 数值比较容差
        
        Returns:
            True 如果答案匹配，否则 False
        """
        # 提取数字
        pred_num = AnswerEvaluator.extract_number(predicted)
        gt_num = AnswerEvaluator.extract_number(ground_truth)
        
        if pred_num is None or gt_num is None:
            # 如果无法提取数字，进行字符串比较
            pred_clean = predicted.strip().lower()
            gt_clean = ground_truth.strip().lower()
            return pred_clean == gt_clean
        
        # 数值比较
        return abs(pred_num - gt_num) < tolerance
    
    @staticmethod
    def evaluate_single(
        predicted: str,
        ground_truth: str
    ) -> Tuple[bool, Optional[float], Optional[float]]:
        """
        评估单个样本
        
        Args:
            predicted: 预测答案
            ground_truth: 标准答案
        
        Returns:
            (是否正确, 预测数值, 标准数值)
        """
        pred_num = AnswerEvaluator.extract_number(predicted)
        gt_num = AnswerEvaluator.extract_number(ground_truth)
        
        is_correct = AnswerEvaluator.compare_answers(predicted, ground_truth)
        
        return is_correct, pred_num, gt_num
    
    @staticmethod
    def calculate_accuracy(results: list) -> float:
        """
        计算准确率
        
        Args:
            results: 布尔值列表 (True 表示正确)
        
        Returns:
            准确率 (0.0 - 1.0)
        """
        if not results:
            return 0.0
        
        correct_count = sum(1 for r in results if r)
        return correct_count / len(results)
    
    @staticmethod
    def format_evaluation_report(
        question: str,
        predicted: str,
        ground_truth: str,
        is_correct: bool
    ) -> str:
        """
        格式化评估报告
        
        Args:
            question: 问题
            predicted: 预测答案
            ground_truth: 标准答案
            is_correct: 是否正确
        
        Returns:
            格式化的报告文本
        """
        pred_num = AnswerEvaluator.extract_number(predicted)
        gt_num = AnswerEvaluator.extract_number(ground_truth)
        
        report = f"""
{'='*60}
评估报告
{'='*60}

问题:
{question}

预测答案: {pred_num if pred_num is not None else 'N/A'}
标准答案: {gt_num if gt_num is not None else 'N/A'}

结果: {'✓ 正确' if is_correct else '✗ 错误'}
{'='*60}
"""
        return report

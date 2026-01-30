"""
Scaling Experiment Runner
自动执行从 8 个 Solver 到 1 个 Solver 的递减实验
"""

import os
import subprocess
import sys
import time

def main():
    # 默认样本数，或者从命令行获取
    # 用法: python run_scaling_experiment.py [max_samples]
    max_samples = "10" 
    if len(sys.argv) > 1:
        max_samples = sys.argv[1]
    
    python_exe = sys.executable
    script_path = "evaluate.py"
    
    # 确保脚本存在
    if not os.path.exists(script_path):
        print(f"错误: 找不到 {script_path}")
        return
    
    print("=" * 60)
    print(f"开始执行扩展性实验: Solver 数量 8 -> 1")
    print(f"每轮样本数: {max_samples}")
    print("=" * 60)
    
    # 循环从 8 到 1
    for num_solvers in range(8, 0, -1):
        print(f"\n" + "-"*40)
        print(f">>> 正在启动实验: NUM_SOLVERS = {num_solvers} <<<")
        print("-"*40)
        
        # 准备环境变量
        env = os.environ.copy()
        env["NUM_SOLVERS"] = str(num_solvers)
        env["NUM_REVIEWERS"] = "1"     # 固定 1 个 Reviewer
        # env["LOG_LEVEL"] = "ERROR"   # 可选: 减少输出干扰
        
        # 构建命令
        # python evaluate.py --max_samples N
        cmd = [python_exe, script_path, "--max_samples", max_samples]
        
        try:
            start_time = time.time()
            
            # 执行子进程
            # check=True 会在非 0 退出码时抛出异常
            result = subprocess.run(cmd, env=env, check=True)
            
            duration = time.time() - start_time
            print(f"\n[√] 成功: NUM_SOLVERS = {num_solvers} (耗时 {duration:.2f}s)")
            
        except subprocess.CalledProcessError as e:
            print(f"\n[X] 失败: NUM_SOLVERS = {num_solvers} (退出码 {e.returncode})")
            print("继续执行下一个实验...")
        except KeyboardInterrupt:
            print("\n用户中断实验")
            break
        except Exception as e:
            print(f"\n[!] 发生未知错误: {e}")
        
        # 实验间隔，避免过热或请求过快
        if num_solvers > 1:
            print("等待 2 秒...")
            time.sleep(2)
        
    print("\n" + "=" * 60)
    print("所有实验流程结束")

if __name__ == "__main__":
    main()

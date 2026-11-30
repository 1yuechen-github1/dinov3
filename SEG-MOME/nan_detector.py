import torch
import numpy as np

class NaNDetector:
    def __init__(self, model, log_stats=True, print_freq=100):
        self.model = model
        self.hooks = []
        self.log_stats = log_stats
        self.print_freq = print_freq
        self.nan_detected = False
        self.stats = {}
        self.step_count = 0
        self.register_hooks()
    
    def forward_hook(self, name):
        def hook(module, input, output):
            # 检查NaN是否已经被发现（如果已发现，避免重复报告）
            if self.nan_detected:
                return
                
            # 检查输出中是否有NaN
            if isinstance(output, torch.Tensor):
                if torch.isnan(output).any():
                    print(f"\n*** NaN首次检测到于模块: {name} ***")
                    print(f"模块类型: {type(module).__name__}")
                    
                    # 打印模块信息
                    if hasattr(module, 'weight') and module.weight is not None:
                        w_mean = module.weight.data.mean().item()
                        w_std = module.weight.data.std().item()
                        print(f"权重统计: 均值={w_mean:.6f}, 标准差={w_std:.6f}")
                        
                    # 打印输入统计信息
                    if isinstance(input, tuple) and len(input) > 0:
                        if isinstance(input[0], torch.Tensor):
                            inp = input[0]
                            print(f"输入形状: {inp.shape}")
                            if not torch.isnan(inp).any():
                                print(f"输入均值: {inp.mean().item():.6f}")
                                print(f"输入标准差: {inp.std().item():.6f}")
                            else:
                                print("输入已经包含NaN")
                    
                    self.nan_detected = True
                    return
                
                # 记录统计信息
                if self.log_stats and self.step_count % self.print_freq == 0:
                    with torch.no_grad():
                        self.stats[name] = {
                            "mean": output.mean().item(),
                            "std": output.std().item()
                        }
                        
            # 处理多输出情况
            elif isinstance(output, (tuple, list)):
                for i, out in enumerate(output):
                    if isinstance(out, torch.Tensor) and torch.isnan(out).any():
                        print(f"\n*** NaN首次检测到于模块: {name}，输出索引[{i}] ***")
                        self.nan_detected = True
                        return
        
        return hook
    
    def register_hooks(self):
        # 为模型中的每个模块注册钩子
        for name, module in self.model.named_modules():
            if name:  # 跳过根模块
                hook = module.register_forward_hook(self.forward_hook(name))
                self.hooks.append(hook)
    
    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
    
    def print_stats(self):
        if self.log_stats and self.stats:
            print("\n=== 层输出统计 (step {}) ===".format(self.step_count))
            for name, stat in self.stats.items():
                print(f"{name}: 均值={stat['mean']:.6f}, 标准差={stat['std']:.6f}")
            # 清除统计信息以准备下一次
            self.stats = {}
    
    def step(self):
        """记录步数并在需要时打印统计信息"""
        self.step_count += 1
        if self.step_count % self.print_freq == 0:
            self.print_stats()
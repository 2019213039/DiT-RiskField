import torch
from model.DiT_model_time import DeepRiskModel  # 确保路径正确
#from model.DiT_model_mini import DeepRiskModel_MINI  # 新增导入


import torch
import torch.nn as nn
import numpy as np
import os
from torch.utils.data import Dataset, DataLoader
import time


def count_parameters(model):
    # 统计总参数
    total_params = sum(p.numel() for p in model.parameters())
    # 统计可训练参数
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"======================================")
    print(f"模型总参数量: {total_params / 1e6:.2f} M (百万)")
    print(f"可训练参数量: {trainable_params / 1e6:.2f} M (百万)")
    print(f"======================================")
    return total_params
def print_parameter_hierarchy(model):
    print(f"{'Layer Name':<40} | {'Parameters':<15}")
    print("-" * 60)
    for name, child in model.named_children():
        num_params = sum(p.numel() for p in child.parameters())
        print(f"{name:<40} | {num_params / 1e6:>10.2f} M")


model = DeepRiskModel()

# 调用
print_parameter_hierarchy(model)
# 实例化模型并打印

count_parameters(model)
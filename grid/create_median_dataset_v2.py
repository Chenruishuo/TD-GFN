#!/usr/bin/env python3
"""
创建median_20^4.pt数据集：80%expert_20^4.pt + 20%random_20^4.pt
严格保持dac_backward.py期望的16个并行轨迹的数据结构
"""

import torch
import numpy as np
import random
from collections import defaultdict

def set_seed(seed=42):
    """设置随机种子确保可重复性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def parse_trajectory_groups(data):
    """
    按照dac_backward.py的逻辑解析轨迹组
    每16个并行轨迹为一组
    """
    trajectory_groups = []
    cur_traj = [[] for _ in range(16)]
    cur_done = [False for _ in range(16)]
    idx = 0
    
    while idx < len(data):
        # 当前组的16个轨迹
        group_start_idx = idx
        
        # 继续直到所有16个轨迹都完成
        while idx < len(data) and not all(cur_done):
            for j in range(16):
                if idx >= len(data):
                    break
                if cur_done[j]:
                    continue
                    
                cur_traj[j].append(idx)
                
                # 检查是否轨迹结束
                if data[idx][4].item():  # done flag
                    cur_done[j] = True
                
                idx += 1
        
        # 保存当前组
        if any(len(traj) > 0 for traj in cur_traj):
            trajectory_groups.append({
                'start_idx': group_start_idx,
                'end_idx': idx,
                'trajectories': [traj[:] for traj in cur_traj],  # 深拷贝
                'data_slice': data[group_start_idx:idx]
            })
        
        # 重置
        cur_traj = [[] for _ in range(16)]
        cur_done = [False for _ in range(16)]
    
    return trajectory_groups

def create_mixed_dataset_v2(expert_data, random_data, expert_ratio=0.8, output_file='median_20^4.pt'):
    """
    创建混合数据集，保持16个并行轨迹的结构
    """
    print("解析expert轨迹组...")
    expert_groups = parse_trajectory_groups(expert_data)
    print(f"Expert有 {len(expert_groups)} 个轨迹组")
    
    print("解析random轨迹组...")
    random_groups = parse_trajectory_groups(random_data)
    print(f"Random有 {len(random_groups)} 个轨迹组")
    
    # 计算需要的组数
    total_expert_groups = len(expert_groups)
    total_random_groups = len(random_groups)
    
    target_expert_groups = int(total_expert_groups * expert_ratio)
    target_random_groups = int(total_random_groups * (1 - expert_ratio))
    
    print(f"将使用 {target_expert_groups} 个expert轨迹组 (总共{total_expert_groups}个)")
    print(f"将使用 {target_random_groups} 个random轨迹组 (总共{total_random_groups}个)")
    
    # 随机选择轨迹组
    selected_expert_groups = random.sample(expert_groups, target_expert_groups)
    selected_random_groups = random.sample(random_groups, target_random_groups)
    
    # 合并所有选中的轨迹组的数据
    mixed_data = []
    
    # 添加expert组的数据
    expert_data_count = 0
    for group in selected_expert_groups:
        mixed_data.extend(group['data_slice'])
        expert_data_count += len(group['data_slice'])
    
    # 添加random组的数据
    random_data_count = 0
    for group in selected_random_groups:
        mixed_data.extend(group['data_slice'])
        random_data_count += len(group['data_slice'])
    
    print(f"混合数据集总长度: {len(mixed_data)}")
    print(f"Expert数据点: {expert_data_count}")
    print(f"Random数据点: {random_data_count}")
    print(f"Expert比例: {expert_data_count / len(mixed_data):.3f}")
    
    # 保存数据集
    torch.save(mixed_data, output_file)
    print(f"已保存混合数据集到: {output_file}")
    
    # 验证数据格式
    print("\\n验证数据格式...")
    if len(mixed_data) > 0:
        sample = mixed_data[0]
        print(f"数据元素类型: {type(sample)}")
        print(f"数据元素长度: {len(sample)}")
        print(f"State形状: {sample[0].shape}")
        print(f"Action形状: {sample[1].shape}")
        print(f"Reward形状: {sample[2].shape}")
        print(f"Next state形状: {sample[3].shape}")
        print(f"Done形状: {sample[4].shape}")
    
    return mixed_data

def main():
    set_seed(42)  # 设置随机种子
    
    print("加载数据集...")
    expert_data = torch.load('expert_20^4.pt')
    random_data = torch.load('random_20^4.pt')
    
    print(f"Expert数据集长度: {len(expert_data)}")
    print(f"Random数据集长度: {len(random_data)}")
    
    # 创建混合数据集 (80% expert + 20% random)
    mixed_data = create_mixed_dataset_v2(expert_data, random_data, expert_ratio=0.8)
    
    print("完成!")

if __name__ == "__main__":
    main()
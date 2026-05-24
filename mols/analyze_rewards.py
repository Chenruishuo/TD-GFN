#!/usr/bin/env python3
"""
分析训练数据集和sampled_mols的reward统计
计算前10、100、1000的reward均值和方差，并转换为normscore
分析sampled_mols中前10、100、1000的分子在训练数据集terminal states中的重叠率
将结果输出到txt文件
"""

import gzip
import pickle
import numpy as np
import argparse
import os
from datetime import datetime

def r2r_back(reward, reward_norm=8, reward_exp=10, R_min=0.1):
    """
    将r2r转换后的reward转换回原始的normscore
    
    Args:
        reward: r2r转换后的reward值
        reward_norm: reward归一化参数，默认8
        reward_exp: reward指数参数，默认10
        R_min: 最小reward值，默认0.1
    
    Returns:
        normscore: 原始的normscore值
    """
    # r2r公式: reward = (normscore/reward_norm) ** reward_exp
    # 反向转换: normscore = reward ** (1/reward_exp) * reward_norm
    normscore = reward ** (1.0 / reward_exp) * reward_norm
    return normscore

def load_offline_data(data_path):
    """
    加载训练数据集
    
    Args:
        data_path: 训练数据集路径
    
    Returns:
        offline_mols: 训练数据集
        terminal_states: 终端状态集合
    """
    print(f"加载训练数据集: {data_path}")
    with open(data_path, 'rb') as f:
        offline_mols = pickle.load(f)
    
    terminal_states = set()
    for item in offline_mols:
        if item[4]:  # done=True表示终端状态
            terminal_states.add(item[3].smiles)
    
    print(f"训练数据集大小: {len(offline_mols)}")
    print(f"终端状态数量: {len(terminal_states)}")
    return offline_mols, terminal_states

def load_sampled_mols(sampled_mols_path):
    """
    加载sampled_mols数据
    
    Args:
        sampled_mols_path: sampled_mols文件路径
    
    Returns:
        sampled_mols: sampled_mols数据
    """
    print(f"加载sampled_mols: {sampled_mols_path}")
    with gzip.open(sampled_mols_path, 'rb') as f:
        sampled_mols = pickle.load(f)
    
    print(f"sampled_mols数量: {len(sampled_mols)}")
    return sampled_mols

def analyze_rewards(mols_data, data_name, reward_norm=8, reward_exp=10, R_min=0.1):
    """
    分析reward数据，计算前10、100、1000的统计信息
    
    Args:
        mols_data: 分子数据列表，格式为[(reward, mol, ...), ...]
        data_name: 数据名称
        reward_norm: reward归一化参数
        reward_exp: reward指数参数
        R_min: 最小reward值
    
    Returns:
        results: 统计结果字典
    """
    print(f"\n=== 分析 {data_name} ===")
    
    # 去重处理：按SMILES去重，保留每个分子最高的reward
    unique_mols = {}
    for item in mols_data:
        reward = item[0]
        mol = item[1]
        smiles = mol.smiles
        
        if smiles not in unique_mols or reward > unique_mols[smiles][0]:
            unique_mols[smiles] = item
    
    # 转换为列表
    unique_mols_list = list(unique_mols.values())
    
    print(f"原始分子数: {len(mols_data)}")
    print(f"去重后分子数: {len(unique_mols_list)}")
    print(f"去重率: {(1 - len(unique_mols_list) / len(mols_data)) * 100:.2f}%")
    
    # 提取rewards
    rewards = [item[0] for item in unique_mols_list]
    rewards = np.array(rewards)
    
    # 转换为normscore
    normscores = [r2r_back(r, reward_norm, reward_exp, R_min) for r in rewards]
    normscores = np.array(normscores)
    
    print(f"总分子数: {len(rewards)}")
    print(f"Reward范围: [{rewards.min():.6f}, {rewards.max():.6f}]")
    print(f"Normscore范围: [{normscores.min():.6f}, {normscores.max():.6f}]")
    
    results = {}
    topks = [10, 100, 1000]
    
    for topk in topks:
        if len(rewards) >= topk:
            # 按reward降序排序
            sorted_indices = np.argsort(rewards)[::-1]
            topk_rewards = rewards[sorted_indices[:topk]]
            topk_normscores = normscores[sorted_indices[:topk]]
            
            results[topk] = {
                'rewards': topk_rewards,
                'normscores': topk_normscores,
                'reward_mean': np.mean(topk_rewards),
                'reward_std': np.std(topk_rewards),
                'normscore_mean': np.mean(topk_normscores),
                'normscore_std': np.std(topk_normscores),
                'indices': sorted_indices[:topk]
            }
            
            print(f"\n前{topk}个分子:")
            print(f"  Reward均值: {results[topk]['reward_mean']:.6f}")
            print(f"  Reward标准差: {results[topk]['reward_std']:.6f}")
            print(f"  Normscore均值: {results[topk]['normscore_mean']:.6f}")
            print(f"  Normscore标准差: {results[topk]['normscore_std']:.6f}")
        else:
            print(f"数据量不足{topk}个，跳过")
    
    return results

def analyze_terminal_overlap(sampled_mols, sampled_results, terminal_states):
    """
    分析sampled_mols中前10、100、1000的分子在训练数据集terminal states中的重叠率
    
    Args:
        sampled_mols: sampled_mols数据
        sampled_results: sampled_mols的统计结果
        terminal_states: 训练数据集的终端状态集合
    
    Returns:
        overlap_results: 重叠分析结果
    """
    print(f"\n=== 分析sampled_mols与训练数据集terminal states的重叠率 ===")
    
    # 对sampled_mols进行去重处理
    unique_sampled_mols = {}
    for item in sampled_mols:
        reward = item[0]
        mol = item[1]
        smiles = mol.smiles
        
        if smiles not in unique_sampled_mols or reward > unique_sampled_mols[smiles][0]:
            unique_sampled_mols[smiles] = item
    
    unique_sampled_mols_list = list(unique_sampled_mols.values())
    print(f"Sampled molecules去重: {len(sampled_mols)} -> {len(unique_sampled_mols_list)}")
    
    overlap_results = {}
    topks = [10, 100, 1000]
    
    for topk in topks:
        if topk in sampled_results:
            indices = sampled_results[topk]['indices']
            # 获取对应的分子SMILES（使用去重后的数据）
            topk_mols = [unique_sampled_mols_list[i][1] for i in indices]  # 获取分子对象
            topk_smiles = [mol.smiles for mol in topk_mols]
            
            # 计算重叠
            overlap_count = sum(1 for smiles in topk_smiles if smiles in terminal_states)
            overlap_rate = overlap_count / topk
            
            overlap_results[topk] = {
                'total': topk,
                'overlap': overlap_count,
                'overlap_rate': overlap_rate
            }
            
            print(f"前{topk}个分子:")
            print(f"  与训练数据集terminal states重叠数量: {overlap_count}")
            print(f"  重叠率: {overlap_rate:.4f} ({overlap_rate*100:.2f}%)")
    
    return overlap_results

def write_results_to_file(output_path, terminal_results, sampled_results, overlap_results, params):
    """
    将分析结果写入txt文件
    
    Args:
        output_path: 输出文件路径
        terminal_results: 训练数据集终端状态结果
        sampled_results: sampled_mols结果
        overlap_results: 重叠率结果
        params: 分析参数
    """
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("训练数据集和Sampled Molecules的Reward分析报告\n")
        f.write("="*80 + "\n")
        f.write(f"分析时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        # 参数信息
        f.write("分析参数:\n")
        f.write(f"  reward_norm: {params['reward_norm']}\n")
        f.write(f"  reward_exp: {params['reward_exp']}\n")
        f.write(f"  R_min: {params['R_min']}\n")
        f.write(f"  max_samples: {params['max_samples']}\n\n")
        
        # 训练数据集终端状态统计
        f.write("="*60 + "\n")
        f.write("训练数据集终端状态统计\n")
        f.write("="*60 + "\n")
        f.write(f"{'TopK':<8} {'Reward均值':<12} {'Reward方差':<12} {'Normscore均值':<15} {'Normscore方差':<15}\n")
        f.write("-" * 70 + "\n")
        
        for topk in [10, 100, 1000]:
            if topk in terminal_results:
                data = terminal_results[topk]
                reward_var = data['reward_std'] ** 2
                normscore_var = data['normscore_std'] ** 2
                f.write(f"{topk:<8} {data['reward_mean']:<12.6f} {reward_var:<12.6f} {data['normscore_mean']:<15.6f} {normscore_var:<15.6f}\n")
        
        # Sampled molecules统计
        f.write(f"\n" + "="*60 + "\n")
        f.write("Sampled Molecules统计\n")
        f.write("="*60 + "\n")
        f.write(f"{'TopK':<8} {'Reward均值':<12} {'Reward方差':<12} {'Normscore均值':<15} {'Normscore方差':<15}\n")
        f.write("-" * 70 + "\n")
        
        for topk in [10, 100, 1000]:
            if topk in sampled_results:
                data = sampled_results[topk]
                reward_var = data['reward_std'] ** 2
                normscore_var = data['normscore_std'] ** 2
                f.write(f"{topk:<8} {data['reward_mean']:<12.6f} {reward_var:<12.6f} {data['normscore_mean']:<15.6f} {normscore_var:<15.6f}\n")
        
        # 重叠率统计
        f.write(f"\n" + "="*60 + "\n")
        f.write("Sampled Molecules与训练数据集Terminal States重叠率\n")
        f.write("="*60 + "\n")
        f.write(f"{'TopK':<8} {'总数量':<8} {'重叠数量':<10} {'重叠率':<10}\n")
        f.write("-" * 40 + "\n")
        
        for topk in [10, 100, 1000]:
            if topk in overlap_results:
                data = overlap_results[topk]
                f.write(f"{topk:<8} {data['total']:<8} {data['overlap']:<10} {data['overlap_rate']:<10.4f}\n")
        
        # 关键发现
        f.write(f"\n" + "="*60 + "\n")
        f.write("关键发现\n")
        f.write("="*60 + "\n")
        
        if 10 in terminal_results and 10 in sampled_results:
            term_data = terminal_results[10]
            samp_data = sampled_results[10]
            
            f.write(f"1. 前10个分子Reward对比:\n")
            f.write(f"   - 训练数据集: 均值={term_data['reward_mean']:.6f}, 方差={term_data['reward_std']**2:.6f}\n")
            f.write(f"   - Sampled: 均值={samp_data['reward_mean']:.6f}, 方差={samp_data['reward_std']**2:.6f}\n")
            f.write(f"   - Sampled比训练数据集高: {samp_data['reward_mean'] - term_data['reward_mean']:.6f}\n")
            
            f.write(f"\n2. 前10个分子Normscore对比:\n")
            f.write(f"   - 训练数据集: 均值={term_data['normscore_mean']:.6f}, 方差={term_data['normscore_std']**2:.6f}\n")
            f.write(f"   - Sampled: 均值={samp_data['normscore_mean']:.6f}, 方差={samp_data['normscore_std']**2:.6f}\n")
            f.write(f"   - Sampled比训练数据集高: {samp_data['normscore_mean'] - term_data['normscore_mean']:.6f}\n")
        
        f.write(f"\n3. 重叠率分析:\n")
        for topk in [10, 100, 1000]:
            if topk in overlap_results:
                data = overlap_results[topk]
                f.write(f"   - 前{topk}个分子: {data['overlap']}/{data['total']} ({data['overlap_rate']*100:.2f}%) 与训练数据集terminal states重叠\n")
        
        f.write(f"\n" + "="*80 + "\n")
        f.write("分析完成!\n")
        f.write("="*80 + "\n")

def main():
    parser = argparse.ArgumentParser(description='分析训练数据集和sampled_mols的reward统计')
    parser.add_argument('--offline_data', default='data/offline-86000-proxy.pkl', 
                       help='训练数据集路径')
    parser.add_argument('--sampled_mols', default='results/online_10000/sampled_mols.pkl.gz',
                       help='sampled_mols文件路径')
    parser.add_argument('--reward_norm', default=8, type=float, help='reward归一化参数')
    parser.add_argument('--reward_exp', default=10, type=float, help='reward指数参数')
    parser.add_argument('--R_min', default=0.1, type=float, help='最小reward值')
    parser.add_argument('--max_samples', default=5000, type=int, help='统计训练数据集中多少个terminal states的reward')
    
    args = parser.parse_args()
    
    print("开始分析reward统计...")
    print(f"参数设置: reward_norm={args.reward_norm}, reward_exp={args.reward_exp}, R_min={args.R_min}, max_samples={args.max_samples}")
    
    # 加载数据
    try:
        offline_mols, terminal_states = load_offline_data(args.offline_data)
    except FileNotFoundError:
        print(f"训练数据集文件不存在: {args.offline_data}")
        return
    
    try:
        sampled_mols = load_sampled_mols(args.sampled_mols)
    except FileNotFoundError:
        print(f"sampled_mols文件不存在: {args.sampled_mols}")
        return
    
    # 分析训练数据集的reward统计
    print("\n" + "="*60)
    print("分析训练数据集")
    print("="*60)
    
    # 提取训练数据集中终端状态的rewards
    terminal_rewards = []
    for item in offline_mols:
        if item[4]:  # done=True表示终端状态
            terminal_rewards.append((item[2], item[3]))  # (reward, mol)
    
    # 限制terminal states的数量
    if len(terminal_rewards) > args.max_samples:
        print(f"训练数据集中有 {len(terminal_rewards)} 个terminal states，随机采样 {args.max_samples} 个")
        # 随机采样，保持数据集的代表性
        import random
        random.seed(42)  # 设置随机种子，确保结果可重现
        terminal_rewards = random.sample(terminal_rewards, args.max_samples)
    else:
        print(f"训练数据集中有 {len(terminal_rewards)} 个terminal states")
    
    terminal_results = analyze_rewards(terminal_rewards, "训练数据集终端状态", 
                                     args.reward_norm, args.reward_exp, args.R_min)
    
    # 分析sampled_mols的reward统计
    print("\n" + "="*60)
    print("分析sampled_mols")
    print("="*60)
    
    sampled_results = analyze_rewards(sampled_mols, "sampled_mols", 
                                    args.reward_norm, args.reward_exp, args.R_min)
    
    # 分析重叠率
    print("\n" + "="*60)
    print("分析重叠率")
    print("="*60)
    
    overlap_results = analyze_terminal_overlap(sampled_mols, sampled_results, terminal_states)
    
    # 确定输出文件路径
    sampled_dir = os.path.dirname(args.sampled_mols)
    output_path = os.path.join(sampled_dir, 'reward_analysis_report.txt')
    
    # 保存结果到文件
    params = {
        'reward_norm': args.reward_norm,
        'reward_exp': args.reward_exp,
        'R_min': args.R_min,
        'max_samples': args.max_samples
    }
    
    write_results_to_file(output_path, terminal_results, sampled_results, overlap_results, params)
    
    print(f"\n分析结果已保存到: {output_path}")
    print("分析完成!")

if __name__ == '__main__':
    main()

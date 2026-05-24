#!/usr/bin/env python3
"""
数据集评估脚本 - 计算任意数据集的L1 Error和KL divergence
支持原数据集和backward数据集格式
"""

import argparse
import os
import sys
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import norm

# 添加必要的类和函数
_dev = [torch.device('cpu')]

def to_tensor(x, dtype, device):
    if torch.is_tensor(x):
        return x.to(device)
    elif isinstance(x, np.ndarray):
        return torch.as_tensor(x, dtype=dtype).to(device)
    elif isinstance(x, list):
        if x == []:
            return torch.zeros(0, dtype=dtype).to(device)
        elif torch.is_tensor(x[0]):
            return torch.stack(x).to(device)
        else:
            return torch.as_tensor(np.array(x), dtype=dtype).to(device)
    else:
        raise TypeError(f"Unsupported input type: {type(x)}")

tf = lambda x: to_tensor(x, dtype=torch.float32, device=_dev[0])

def set_device(dev):
    _dev[0] = dev

def func_corners(x):
    ax = abs(x)
    return (ax > 0.5).prod(-1) * 0.5 + ((ax < 0.8) * (ax > 0.6)).prod(-1) * 2 + 1e-3

class GridEnv:
    def __init__(self, horizon, ndim=2, xrange=[-1, 1], func=None, allow_backward=False):
        self.horizon = horizon
        self.start = [xrange[0]] * ndim
        self.ndim = ndim
        self.width = xrange[1] - xrange[0]
        self.func = (
            (lambda x: ((torch.cos(x * 50) + 1) * norm.pdf(x * 5)).prod(-1) + 0.01)
            if func is None else func)
        self.xspace = torch.linspace(*xrange, horizon).to(_dev[0])
        self.allow_backward = allow_backward
        self._true_density = None

    def obs(self, s=None):
        s = torch.as_tensor(self._state if s is None else s, dtype=torch.int32, device=_dev[0])
        z = torch.zeros((self.horizon * self.ndim), dtype=torch.float32, device=_dev[0])
        z[np.arange(len(s)) * self.horizon + s.cpu().numpy()] = 1
        return z
    
    def obs2s(self, obs):
        return torch.argmax(obs.reshape((self.ndim, self.horizon)), 1)

    def s2x(self, s):
        return (self.obs(s).reshape((self.ndim, self.horizon)) * self.xspace[None, :]).sum(1)
    
    def s2mode(self, s):
        """将状态转换为mode表示
        返回: ndarray，每个维度为1表示在正mode，-1表示在负mode，0表示不在mode中
        """
        ret = torch.zeros(self.ndim, dtype=torch.int32, device=_dev[0])
        x = self.s2x(s)
        ret += ((x > 0.6) * (x < 0.8)).int()
        ret += -1 * ((x > -0.8) * (x < -0.6)).int()
        return ret

    def parent_transitions(self, s, used_stop_action):
        if used_stop_action:
            return [self.obs(s)], [self.ndim]
        parents = []
        actions = []
        for i in range(self.ndim):
            if s[i] > 0:
                sp = s + 0
                sp[i] -= 1
                if sp.max() == self.horizon-1:
                    continue
                parents += [self.obs(sp)]
                actions += [i]
        return parents, actions

    def true_density(self):
        if self._true_density is not None:  
            return self._true_density
        import itertools
        all_int_states = torch.as_tensor(list(itertools.product(*[list(range(self.horizon))]*self.ndim)), 
                                        dtype=torch.int32, device=_dev[0])
        state_mask = torch.tensor([len(self.parent_transitions(s, False)[0]) > 0 or sum(s) == 0
                                  for s in all_int_states])
        all_xs = (all_int_states.to(torch.float32) / (self.horizon-1) *
                  (self.xspace[-1] - self.xspace[0]) + self.xspace[0])
        traj_rewards = self.func(all_xs)[state_mask]
        self._true_density = (traj_rewards / traj_rewards.sum(),
                              list(map(tuple, all_int_states[state_mask].cpu().numpy())),
                              traj_rewards)
        return self._true_density

def extract_end_states_from_dataset(dataset_data, env, dataset_type='auto'):
    """
    从数据集中提取终端状态列表
    
    Args:
        dataset_data: 加载的数据集数据
        env: GridEnv环境实例
        dataset_type: 数据集类型 ('original', 'backward', 'auto')
    
    Returns:
        list: 终端状态列表，每个元素是一个tuple
    """
    end_states = []
    
    if dataset_type == 'auto':
        # 自动检测数据集类型
        if isinstance(dataset_data, dict) and 'backward_data' in dataset_data:
            dataset_type = 'backward'
        elif isinstance(dataset_data, list):
            dataset_type = 'original'
        else:
            raise ValueError(f"无法识别的数据集格式: {type(dataset_data)}")
    
    if dataset_type == 'backward':
        # Backward数据集格式: dict with 'backward_data', 'backward_trajs', etc.
        if 'backward_trajs' in dataset_data:
            # 从轨迹中提取终端状态
            for traj in dataset_data['backward_trajs']:
                if len(traj) > 0:
                    # 轨迹的最后一步的next_obs就是终端状态
                    last_step = traj[-1]
                    next_obs = last_step[3]  # next_obs字段
                    if torch.is_tensor(next_obs) and next_obs.dim() > 0:
                        end_obs = next_obs[0] if next_obs.dim() > 1 else next_obs
                    else:
                        end_obs = next_obs
                    
                    if torch.is_tensor(end_obs):
                        end_state = tuple(env.obs2s(end_obs).cpu().numpy())
                    else:
                        end_state = tuple(env.obs2s(torch.as_tensor(end_obs, dtype=torch.float32)).cpu().numpy())
                    end_states.append(end_state)
        else:
            # 从backward_data中提取
            print("警告: 从backward_data中提取终端状态，可能不准确")
            for step in dataset_data['backward_data']:
                # 检查done标志
                done_field = step[4]
                if torch.is_tensor(done_field):
                    done_flag = done_field[0].item() if done_field.dim() > 0 else done_field.item()
                else:
                    done_flag = done_field
                
                if done_flag:  # done标志为True
                    next_obs = step[3]  # next_obs字段
                    if torch.is_tensor(next_obs) and next_obs.dim() > 0:
                        end_obs = next_obs[0] if next_obs.dim() > 1 else next_obs
                    else:
                        end_obs = next_obs
                    
                    if torch.is_tensor(end_obs):
                        end_state = tuple(env.obs2s(end_obs).cpu().numpy())
                    else:
                        end_state = tuple(env.obs2s(torch.as_tensor(end_obs, dtype=torch.float32)).cpu().numpy())
                    end_states.append(end_state)
    
    elif dataset_type in ['original', 'mixed']:
        # 原数据集格式: list of steps (包括mixed数据集)
        steps = dataset_data
        for step in steps:
            # 检查done标志
            done_flag = step[4]
            if torch.is_tensor(done_flag):
                done_flag = done_flag.item()
            
            if done_flag:  # done标志为True，这是轨迹的最后一步
                next_obs = step[3]  # next_obs字段
                if torch.is_tensor(next_obs) and next_obs.dim() > 0:
                    end_obs = next_obs[0] if next_obs.dim() > 1 else next_obs
                else:
                    end_obs = next_obs
                
                if torch.is_tensor(end_obs):
                    end_state = tuple(env.obs2s(end_obs).cpu().numpy())
                else:
                    end_state = tuple(env.obs2s(torch.as_tensor(end_obs, dtype=torch.float32)).cpu().numpy())
                end_states.append(end_state)
    
    else:
        raise ValueError(f"不支持的数据集类型: {dataset_type}")
    
    print(f"提取到 {len(end_states)} 个终端状态")
    return end_states

def compute_modes_from_states(env, visited_states):
    """
    从访问的状态中计算发现的modes数量
    
    Args:
        env: GridEnv环境
        visited_states: 访问过的状态列表，每个元素是tuple
    
    Returns:
        tuple: (发现的modes数量, 所有可能的modes数量, mode覆盖率)
    """
    if not visited_states:
        return 0, 0, 0.0
    
    # 初始化mode字典，所有可能的mode组合
    mode_dict = {k: False for k in np.ndindex(tuple([2,]*env.ndim))}
    
    # 计算每个状态的mode
    for state in visited_states:
        # 将tuple转换为tensor
        state_tensor = torch.as_tensor(state, dtype=torch.int32, device=_dev[0])
        smode = env.s2mode(state_tensor)
        
        # 转换为二进制表示 (smode+1)/2，并过滤掉全零的情况
        if smode.prod() != 0:  # 至少有一个维度在mode中
            mode_binary = ((smode + 1) / 2).int().cpu().numpy()
            mode_tuple = tuple(mode_binary)
            if mode_tuple in mode_dict:
                mode_dict[mode_tuple] = True
    
    # 统计发现的modes
    num_modes_found = len([None for k, v in mode_dict.items() if v is True])
    total_possible_modes = len(mode_dict)
    mode_coverage = num_modes_found / total_possible_modes if total_possible_modes > 0 else 0.0
    
    return num_modes_found, total_possible_modes, mode_coverage

def compute_empirical_distribution_error(env, visited_states):
    """
    计算经验分布误差（L1 Error和KL散度）
    
    Args:
        env: GridEnv环境
        visited_states: 访问过的状态列表，每个元素是tuple
    
    Returns:
        tuple: (L1 Error, KL divergence)
    """
    if not len(visited_states):
        return 1, 100
    
    # 统计访问频次
    hist = defaultdict(int)
    for state in visited_states:
        hist[state] += 1
    
    # 获取真实密度
    true_density_values, end_states, true_rewards = env.true_density()
    true_density = tf(true_density_values)
    
    # 计算经验密度
    Z = sum([hist[state] for state in end_states])
    if Z == 0:
        print("警告: 没有找到有效的终端状态")
        return 1, 100
        
    estimated_density = tf([hist[state] / Z for state in end_states])
    
    # 计算L1距离
    l1_error = torch.abs(estimated_density - true_density).mean().item()
    
    # 计算KL散度
    kl_divergence = (true_density * torch.log((true_density + 1e-7) / (estimated_density + 1e-7))).mean().item()
    
    return l1_error, kl_divergence

def analyze_dataset(dataset_path, ndim=4, horizon=8, device='cpu', expert_ratio=0.5, replay_size=20000):
    """
    分析数据集并计算性能指标
    
    Args:
        dataset_path: 数据集文件路径
        ndim: 环境维度
        horizon: 环境水平线
        device: 计算设备
        expert_ratio: mixed数据集中expert数据的比例
        replay_size: 从数据集中选取的样本数量
    
    Returns:
        dict: 包含各种统计信息的字典
    """
    # 设置设备
    global _dev
    _dev[0] = torch.device(device)
    
    # 创建环境
    env = GridEnv(horizon, ndim, func=func_corners, allow_backward=False)
    
    # 检测是否为mixed数据集
    is_mixed = 'mixed' in dataset_path.lower()
    
    if is_mixed:
        print(f"检测到mixed数据集: {dataset_path}")
        # 加载mixed数据集的组件
        try:
            if ndim == 4 and horizon == 8:
                expert_data = torch.load('expert.pt', weights_only=False)
                random_data = torch.load('random.pt', weights_only=False)
            else:
                expert_data = torch.load(f'expert_{horizon}^{ndim}.pt', weights_only=False)
                random_data = torch.load(f'random_{horizon}^{ndim}.pt', weights_only=False)
            
            # 按expert_ratio混合数据
            expert_size = int(len(expert_data) * expert_ratio)
            random_size = int(len(random_data) * (1 - expert_ratio))
            
            # 截取数据
            expert_subset = expert_data[:expert_size] if expert_size <= len(expert_data) else expert_data
            random_subset = random_data[:random_size] if random_size <= len(random_data) else random_data
            
            # 合并数据
            dataset_data = expert_subset + random_subset
            dataset_type = 'mixed'
            total_samples = len(dataset_data)
            total_trajs = sum(1 for step in dataset_data if step[4])
            print(f"混合数据集: Expert({len(expert_subset)}) + Random({len(random_subset)}) = {total_samples} 个样本, {total_trajs} 条轨迹")
            
        except Exception as e:
            print(f"加载mixed数据集组件失败: {e}")
            print("尝试直接加载mixed数据集文件...")
            try:
                dataset_data = torch.load(dataset_path, weights_only=False)
                if isinstance(dataset_data, dict) and 'backward_data' in dataset_data:
                    dataset_type = 'backward'
                    total_samples = len(dataset_data['backward_data'])
                    total_trajs = len(dataset_data.get('backward_trajs', []))
                    print(f"检测到mixed backward数据集: {total_samples} 个样本, {total_trajs} 条轨迹")
                elif isinstance(dataset_data, list):
                    dataset_type = 'mixed'
                    total_samples = len(dataset_data)
                    total_trajs = sum(1 for step in dataset_data if step[4])
                    print(f"检测到mixed原数据集: {total_samples} 个样本, {total_trajs} 条轨迹")
                else:
                    print(f"未知的数据集格式: {type(dataset_data)}")
                    return None
            except Exception as e2:
                print(f"加载数据集失败: {e2}")
                return None
    else:
        # 加载非mixed数据集
        print(f"正在加载数据集: {dataset_path}")
        try:
            dataset_data = torch.load(dataset_path, weights_only=False)
        except Exception as e:
            print(f"加载数据集失败: {e}")
            return None
        
        # 检测数据集类型
        if isinstance(dataset_data, dict) and 'backward_data' in dataset_data:
            dataset_type = 'backward'
            total_samples = len(dataset_data['backward_data'])
            total_trajs = len(dataset_data.get('backward_trajs', []))
            print(f"检测到backward数据集: {total_samples} 个样本, {total_trajs} 条轨迹")
        elif isinstance(dataset_data, list):
            dataset_type = 'original'
            total_samples = len(dataset_data)
            # 计算轨迹数量（统计done=True的数量）
            total_trajs = sum(1 for step in dataset_data if step[4])
            print(f"检测到原数据集: {total_samples} 个样本, {total_trajs} 条轨迹")
        else:
            print(f"未知的数据集格式: {type(dataset_data)}")
            return None
    
    # 根据replay_size截取数据集
    if replay_size > 0 and total_samples > replay_size:
        print(f"数据集样本数 {total_samples} 超过 replay_size {replay_size}，截取前 {replay_size} 个样本...")
        if dataset_type == 'backward':
            # 对于backward数据集，截取backward_data
            dataset_data['backward_data'] = dataset_data['backward_data'][:replay_size]
            total_samples = len(dataset_data['backward_data'])
            # 重新计算轨迹数
            total_trajs = sum(1 for step in dataset_data['backward_data'] if step[4])
            # 更新backward_trajs（如果存在）
            if 'backward_trajs' in dataset_data:
                # 重新计算backward_trajs，只保留在截取范围内的轨迹
                new_trajs = []
                for traj in dataset_data['backward_trajs']:
                    if len(traj) > 0 and all(step_idx < replay_size for step_idx in traj):
                        new_trajs.append(traj)
                dataset_data['backward_trajs'] = new_trajs
        elif dataset_type in ['original', 'mixed']:
            # 对于原数据集和mixed数据集，直接截取
            dataset_data = dataset_data[:replay_size]
            total_samples = len(dataset_data)
            total_trajs = sum(1 for step in dataset_data if step[4])
        print(f"截取后: {total_samples} 个样本, {total_trajs} 条轨迹")
    
    # 提取终端状态
    try:
        end_states = extract_end_states_from_dataset(dataset_data, env, dataset_type)
    except Exception as e:
        print(f"提取终端状态失败: {e}")
        return None
    
    if not end_states:
        print("错误: 没有找到终端状态")
        return None
    
    # 计算L1 Error和KL divergence
    print("正在计算L1 Error和KL divergence...")
    l1_error, kl_divergence = compute_empirical_distribution_error(env, end_states)
    
    # 计算modes
    print("正在计算modes...")
    num_modes_found, total_possible_modes, mode_coverage = compute_modes_from_states(env, end_states)
    
    # 统计信息
    unique_end_states = len(set(end_states))
    state_freq = defaultdict(int)
    for state in end_states:
        state_freq[state] += 1
    
    most_common_state = max(state_freq.items(), key=lambda x: x[1])
    least_common_state = min(state_freq.items(), key=lambda x: x[1])
    
    # 获取真实分布信息
    true_density, true_end_states, true_rewards = env.true_density()
    total_possible_states = len(true_end_states)
    coverage = unique_end_states / total_possible_states
    
    results = {
        'dataset_path': dataset_path,
        'dataset_type': dataset_type,
        'total_samples': total_samples,
        'total_trajectories': total_trajs,
        'total_end_states': len(end_states),
        'unique_end_states': unique_end_states,
        'total_possible_states': total_possible_states,
        'state_coverage': coverage,
        'l1_error': l1_error,
        'kl_divergence': kl_divergence,
        'num_modes_found': num_modes_found,
        'total_possible_modes': total_possible_modes,
        'mode_coverage': mode_coverage,
        'most_common_state': most_common_state,
        'least_common_state': least_common_state
    }
    
    return results

def print_results(results):
    """打印分析结果"""
    if results is None:
        print("分析失败")
        return
    
    print("\n" + "="*60)
    print("数据集分析结果")
    print("="*60)
    print(f"数据集路径: {results['dataset_path']}")
    print(f"数据集类型: {results['dataset_type']}")
    print(f"总样本数: {results['total_samples']:,}")
    print(f"总轨迹数: {results['total_trajectories']:,}")
    print(f"终端状态数: {results['total_end_states']:,}")
    print(f"唯一终端状态数: {results['unique_end_states']:,}")
    print(f"可能的终端状态总数: {results['total_possible_states']:,}")
    print(f"状态覆盖率: {results['state_coverage']:.4f} ({results['state_coverage']*100:.2f}%)")
    print()
    print("性能指标:")
    print(f"L1 Error: {results['l1_error']:.6f}")
    print(f"KL Divergence: {results['kl_divergence']:.6f}")
    print()
    print("Modes分析:")
    print(f"发现的modes数量: {results['num_modes_found']}")
    print(f"所有可能的modes数量: {results['total_possible_modes']}")
    print(f"Mode覆盖率: {results['mode_coverage']:.4f} ({results['mode_coverage']*100:.2f}%)")
    print()
    print("状态分布:")
    print(f"最常见状态: {results['most_common_state'][0]} (出现 {results['most_common_state'][1]} 次)")
    print(f"最少见状态: {results['least_common_state'][0]} (出现 {results['least_common_state'][1]} 次)")
    print("="*60)

def main():
    parser = argparse.ArgumentParser(description='评估数据集的L1 Error和KL divergence')
    parser.add_argument('dataset', type=str, help='数据集文件路径')
    parser.add_argument('--ndim', type=int, default=4, help='环境维度 (默认: 4)')
    parser.add_argument('--horizon', type=int, default=8, help='环境水平线 (默认: 8)')
    parser.add_argument('--device', type=str, default='cpu', help='计算设备 (默认: cpu)')
    parser.add_argument('--expert_ratio', type=float, default=0.5, help='mixed数据集中expert数据比例 (默认: 0.5)')
    parser.add_argument('--replay_size', type=int, default=20000, help='从数据集中选取的样本数量 (默认: 20000)')
    parser.add_argument('--output', type=str, help='指定输出JSON文件路径 (不指定则自动生成)')
    
    args = parser.parse_args()
    
    # 检查文件是否存在
    if not os.path.exists(args.dataset):
        print(f"错误: 数据集文件不存在: {args.dataset}")
        sys.exit(1)
    
    # 分析数据集
    results = analyze_dataset(args.dataset, args.ndim, args.horizon, args.device, args.expert_ratio, args.replay_size)
    
    # 打印结果
    print_results(results)
    
    if results:
        # 自动生成JSON文件名，包含replay_size信息
        dataset_name = os.path.splitext(os.path.basename(args.dataset))[0]
        json_output = f"{dataset_name}_{args.replay_size}.json"
        
        # 如果用户指定了output，优先使用用户指定的路径
        if args.output:
            json_output = args.output
        
        # 保存JSON格式结果
        try:
            import json
            with open(json_output, 'w') as f:
                # 将tuple转换为字符串以便JSON序列化
                output_results = results.copy()
                output_results['most_common_state'] = [str(results['most_common_state'][0]), results['most_common_state'][1]]
                output_results['least_common_state'] = [str(results['least_common_state'][0]), results['least_common_state'][1]]
                json.dump(output_results, f, indent=2)
            print(f"\n📄 结果已保存到: {json_output}")
            print(f"   L1 Error: {results['l1_error']:.6f}")
            print(f"   KL Divergence: {results['kl_divergence']:.6f}")
            print(f"   Modes Found: {results['num_modes_found']}/{results['total_possible_modes']} ({results['mode_coverage']*100:.2f}%)")
        except Exception as e:
            print(f"保存JSON结果失败: {e}")

if __name__ == '__main__':
    main()

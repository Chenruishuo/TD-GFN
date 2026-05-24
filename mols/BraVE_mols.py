"""
BraVE (Branch Value Estimation) adaptation for molecular generation.
This module faithfully adapts the BraVE algorithm to work with molecular generation tasks.

BraVE key ideas:
1. Model action space as a branch structure
2. Estimate values at each branch node (continue vs stop)
3. Use depth penalty to encourage early stopping
4. Combine BVE loss with Q-learning loss

完整实现包括：
- Action branch计算（从当前分子回溯到父分子）
- 深度惩罚的BVE损失
- BC penalty（行为克隆惩罚）
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Tuple, Dict, Optional
from copy import deepcopy


def compute_action_branch_molecular(mdp, mol, max_depth=8):
    """
    计算分子的action branch（从当前分子回溯到空分子的路径）。
    
    类似原始BraVE的compute_action_branch，但适配到分子生成。
    返回从当前分子到空分子的父节点序列。
    
    Args:
        mdp: 分子MDP
        mol: 当前分子
        max_depth: 最大深度
        
    Returns:
        List[(mol, action)]: 从当前分子到空分子的路径，每个元素是(分子，到达该分子的动作)
    """
    branch = [(mol, None)]  # 当前分子（叶子节点）
    current_mol = mol
    
    # 回溯到空分子
    while len(current_mol.blocks) > 0 and len(branch) < max_depth:
        # 获取所有父节点
        parents = mdp.parents(current_mol)
        if not parents:
            break
        
        # 选择第一个父节点（在训练时会遍历所有父节点）
        parent_mol, action = parents[0]
        branch.append((parent_mol, action))
        current_mol = parent_mol
    
    return branch


def compute_greedy_action(model, mdp, state, device):
    """
    使用贪婪策略计算最佳动作（类似 BraVE 中的 compute_action）。
    
    Args:
        model: 当前策略模型
        mdp: 分子MDP
        state: 当前状态（分子）
        device: PyTorch设备
        
    Returns:
        最佳动作 (block_idx, stem_idx) 或 (-1, 0) 表示停止
    """
    with torch.no_grad():
        s_batch = mdp.mols2batch([mdp.mol2repr(state)])
        stem_out, mol_out = model(s_batch, None)
        
        # 找到最大值的动作
        max_stem_val = stem_out.max().item()
        max_mol_val = mol_out[0, 0].item()
        
        # 如果停止的值更大，则停止
        if max_mol_val > max_stem_val:
            return (-1, 0)
        else:
            # 找到最大stem和block
            flat_idx = stem_out.argmax().item()
            num_blocks = stem_out.shape[-1]
            stem_idx = flat_idx // num_blocks
            block_idx = flat_idx % num_blocks
            return (block_idx, stem_idx)


def compute_bc_penalty(greedy_actions, behavior_actions, action_dim=2, penalty_coef=0.001):
    """
    计算行为克隆惩罚（BC Penalty）。
    
    衡量当前策略选择的动作与行为策略动作的差异。
    
    Args:
        greedy_actions: 当前策略选择的贪婪动作 List[(block_idx, stem_idx)]
        behavior_actions: 行为策略的动作 List[(block_idx, stem_idx)]
        action_dim: 动作维度
        penalty_coef: 惩罚系数，用于控制penalty强度（默认0.001）
        
    Returns:
        BC penalty值（标量）
    """
    penalties = []
    for greedy_a, behavior_a in zip(greedy_actions, behavior_actions):
        # 将动作转换为one-hot或数值表示
        # 对于停止动作 (-1, 0)，使用特殊编码
        if greedy_a[0] == -1:
            greedy_vec = 0
        else:
            greedy_vec = greedy_a[0] + greedy_a[1] * 105  # 假设105个blocks
            
        if behavior_a[0] == -1:
            behavior_vec = 0
        else:
            behavior_vec = behavior_a[0] + behavior_a[1] * 105
        
        # L2距离的平方，应用系数降低penalty强度
        penalty = penalty_coef * (greedy_vec - behavior_vec) ** 2
        penalties.append(penalty)
    
    return torch.tensor(penalties, dtype=torch.float)


def compute_td_targets_brave(
    model,
    target_model,
    mdp,
    s_batch,
    original_states,
    behavior_actions,
    r_batch,
    d_batch,
    gamma: float,
    q_weight: float,
    device,
    floatX,
    use_bc_penalty: bool = True,
    bc_penalty_coef: float = 0.001
) -> torch.Tensor:
    """
    计算 BraVE 风格的 TD 目标（完整版本）。
    
    忠实于原始 BraVE 的 TD target 计算：
    td_targets = rewards + gamma * q_weight * target_q_value - bc_penalty * (1 - dones)
    
    Args:
        model: 当前模型
        target_model: 目标模型
        mdp: 分子MDP
        s_batch: 状态批次（PyG batch）
        original_states: 原始分子状态列表
        behavior_actions: 行为策略动作（从离线数据）
        r_batch: 奖励批次
        d_batch: 完成标志批次
        gamma: 折扣因子
        q_weight: Q值权重（类似原始BraVE中的q_weight）
        device: PyTorch设备
        floatX: 浮点类型
        use_bc_penalty: 是否使用BC惩罚
        
    Returns:
        TD 目标值
    """
    with torch.no_grad():
        # 使用当前模型选择贪婪动作（类似原始BraVE）
        greedy_actions = []
        for state in original_states:
            action = compute_greedy_action(model, mdp, state, device)
            greedy_actions.append(action)
        
        # 使用目标网络评估这些动作的值
        stem_out_target, mol_out_target = target_model(s_batch, None)
        
        # 计算每个状态的目标Q值
        target_q_values = []
        for i, action in enumerate(greedy_actions):
            if action[0] == -1:  # 停止动作
                q_val = mol_out_target[i, 0]
            else:
                block_idx, stem_idx = action
                # 需要找到对应stem在batch中的位置
                stem_start = s_batch._slice_dict['stems'][i]
                stem_end = s_batch._slice_dict['stems'][i + 1]
                if stem_idx < (stem_end - stem_start):
                    q_val = stem_out_target[stem_start + stem_idx, block_idx]
                else:
                    q_val = torch.tensor(0.0, device=device, dtype=floatX)
            target_q_values.append(q_val)
        
        target_q_values = torch.stack(target_q_values).to(floatX)
        
        # 计算BC penalty（如果启用）
        if use_bc_penalty and behavior_actions is not None:
            bc_penalty = compute_bc_penalty(greedy_actions, behavior_actions, penalty_coef=bc_penalty_coef).to(device).to(floatX)
        else:
            bc_penalty = torch.zeros_like(r_batch)
        
        # 计算 TD 目标（完整原始BraVE公式）
        # td_targets = rewards + gamma * q_weight * target_q_value - bc_penalty * (1 - dones)
        td_targets = r_batch + gamma * q_weight * target_q_values - bc_penalty * (1 - d_batch)
        
    return td_targets


def compute_bve_loss_full(
    model,
    mdp,
    original_states,
    original_actions,
    td_targets,
    delta: float,
    device,
    floatX
) -> torch.Tensor:
    """
    计算完整的 BraVE 损失（包括action branch和深度惩罚）。
    
    忠实于原始BraVE实现：
    1. 计算每个样本的action branch（从当前状态回溯到空状态）
    2. 对branch中的每个节点计算BVE
    3. 应用深度惩罚：depth_penalty = delta * (depth + 1)
    
    Args:
        model: 当前模型
        mdp: 分子MDP
        original_states: 原始状态列表
        original_actions: 原始动作列表
        td_targets: TD 目标值
        delta: 深度惩罚乘数
        device: PyTorch设备
        floatX: 浮点类型
        
    Returns:
        BraVE 损失值
    """
    loss_terms = []
    
    for i, (state, action) in enumerate(zip(original_states, original_actions)):
        target = td_targets[i]
        
        # 计算action branch
        branch = compute_action_branch_molecular(mdp, state, max_depth=8)
        
        # 叶子节点损失（深度0）
        s_batch = mdp.mols2batch([mdp.mol2repr(state)])
        stem_out, mol_out = model(s_batch, None)
        
        if action[0] == -1:  # 停止动作
            q_val = mol_out[0, 0]
        else:
            block_idx, stem_idx = action
            if stem_idx < stem_out.shape[0]:
                q_val = stem_out[stem_idx, block_idx]
            else:
                q_val = torch.tensor(0.0, device=device, dtype=floatX)
        
        leaf_loss = (q_val - target).pow(2)
        loss_terms.append(leaf_loss)
        
        # 分支节点损失（带深度惩罚）
        for depth, (parent_mol, parent_action) in enumerate(branch[1:]):
            if len(parent_mol.blocks) == 0:
                break  # 到达空分子
            
            # 计算父节点的Q值
            parent_batch = mdp.mols2batch([mdp.mol2repr(parent_mol)])
            parent_stem_out, parent_mol_out = model(parent_batch, None)
            
            # 计算所有可能动作的值
            max_val = torch.max(parent_stem_out.max(), parent_mol_out[0, 0])
            
            # 应用深度惩罚并计算loss（重要：先计算loss再更新target）
            depth_penalty = delta * (depth + 1)
            branch_loss = ((max_val - target) * depth_penalty).pow(2)
            loss_terms.append(branch_loss)
            
            # 更新target为max(previous_target, max_val)
            target = torch.maximum(target, max_val)
    
    if loss_terms:
        # 归一化：对loss求平均，避免长branch导致过大的loss
        total_loss = torch.mean(torch.stack(loss_terms))
        # 可选：进一步按样本数归一化（已通过mean实现）
        return total_loss
    else:
        return torch.zeros(1, device=device, dtype=floatX)


def train_brave_step(
    model,
    target_model,
    opt,
    dataset,
    mbsize: int,
    gamma: float = 0.9,
    delta: float = 1.0,
    q_loss_multiplier: float = 10.0,
    q_weight: float = 0.5,
    device=None,
    gail=None,
    use_full_bve: bool = True,
    use_bc_penalty: bool = True,
    bc_penalty_coef: float = 0.001
) -> Tuple[float, float]:
    """
    BraVE 训练的一步（完整实现）。
    
    训练流程：
    1. 从replay buffer采样
    2. 提取behavior actions（用于BC penalty）
    3. 使用当前策略选择动作
    4. 使用目标网络计算TD targets（包含BC penalty）
    5. 计算完整BVE loss（包含action branch和深度惩罚）
    6. 计算Q loss
    7. 更新网络
    
    Args:
        model: 当前模型
        target_model: 目标模型
        opt: 优化器
        dataset: 数据集
        mbsize: 批次大小
        gamma: 折扣因子
        delta: 深度惩罚乘数
        q_loss_multiplier: Q损失权重
        q_weight: Q值权重（用于TD target计算）
        device: PyTorch设备
        gail: GAIL模型（如果使用）
        use_full_bve: 是否使用完整BVE损失（包括深度惩罚）
        use_bc_penalty: 是否使用BC penalty
        
    Returns:
        (bve_loss, q_loss) 损失元组
    """
    # 采样数据
    data, data_mask = dataset.offline_sample(mbsize, gail)
    p, pb, a, r, s, d, mols, p_beta, p_beta_batch, a_beta, original_s = dataset.sample2batch(data)
    
    ntransitions = r.shape[0]
    
    # 提取behavior actions（离线数据中的动作）
    behavior_actions = [tuple(action) for action in a.cpu().numpy()]
    
    # 计算 TD 目标（使用target网络，包含BC penalty）
    td_targets = compute_td_targets_brave(
        model, target_model, dataset.mdp, s, original_s, behavior_actions,
        r, d, gamma, q_weight, device, dataset.floatX,
        use_bc_penalty=use_bc_penalty,
        bc_penalty_coef=bc_penalty_coef
    )
    
    if use_full_bve:
        # 使用完整BVE损失（包括action branch和深度惩罚）
        actions_list = [tuple(action) for action in a.cpu().numpy()]
        bve_loss = compute_bve_loss_full(
            model, dataset.mdp, original_s, actions_list,
            td_targets, delta, device, dataset.floatX
        )
    else:
        # 使用简化的BVE损失（向后兼容）
        stem_out_p, mol_out_p = model(p, None)
        q_values = model.index_output_by_action(p, stem_out_p, mol_out_p[:, 0], a)
        
        # 聚合到每个样本
        q_values_per_sample = torch.zeros(ntransitions, device=device, dtype=dataset.floatX)
        for i in range(len(q_values)):
            sample_idx = pb[i].item()
            q_values_per_sample[sample_idx] = torch.logsumexp(
                torch.stack([q_values_per_sample[sample_idx], q_values[i]]), 
                dim=0
            )
        bve_loss = ((q_values_per_sample - td_targets) ** 2).mean()
    
    # 计算 Q 损失
    stem_out_p, mol_out_p = model(p, None)
    q_values = model.index_output_by_action(p, stem_out_p, mol_out_p[:, 0], a)
    
    q_values_per_sample = torch.zeros(ntransitions, device=device, dtype=dataset.floatX)
    counts = torch.zeros(ntransitions, device=device, dtype=dataset.floatX)
    for i in range(len(q_values)):
        sample_idx = pb[i].item()
        q_values_per_sample[sample_idx] += q_values[i]
        counts[sample_idx] += 1
    q_values_per_sample = q_values_per_sample / (counts + 1e-10)
    
    q_loss = ((q_values_per_sample - td_targets) ** 2).mean()
    
    # 总损失（忠实于原始BraVE）
    total_loss = bve_loss + q_loss_multiplier * q_loss
    
    # 反向传播
    opt.zero_grad()
    total_loss.backward()
    opt.step()
    
    return bve_loss.item(), q_loss.item()


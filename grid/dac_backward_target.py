import argparse
import copy
import gzip
import heapq
import itertools
import os
import pickle
from collections import defaultdict
from itertools import count

import numpy as np
from scipy.stats import norm
from tqdm import tqdm
import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical
import random
import wandb
import sys

class WandBLogger:
    def __init__(self):
        self.console = sys.stdout

    def log(self, data, step=None):
        if step is not None:
            wandb.log(data, step=step)
            self.console.write(f"wandb.log: Step {step}: {data}\n")
        else:
            wandb.log(data)
            self.console.write(f"wandb.log: {data}\n")

logger = WandBLogger()

parser = argparse.ArgumentParser()
parser.add_argument("--group", default='clamped', type=str)
parser.add_argument("--save_path", default='models', type=str)
parser.add_argument("--device", default='cpu', type=str)
parser.add_argument("--seed", default=0, type=int)
parser.add_argument("--dataType", default='null.pt', type=str)
parser.add_argument("--expert_ratio", default=0.5, type=float)
parser.add_argument("--progress", action='store_true')
parser.add_argument("--replay_size", default=20000, type=int)

#
parser.add_argument("--method", default='dac_backward', type=str)
parser.add_argument("--mask_type", default='edge', type=str)
parser.add_argument("--learning_rate", default=1e-5, help="Learning rate", type=float)
parser.add_argument("--opt", default='adam', type=str)
parser.add_argument("--adam_beta1", default=0.9, type=float)
parser.add_argument("--adam_beta2", default=0.999, type=float)
parser.add_argument("--momentum", default=0.9, type=float)
parser.add_argument("--mbsize", default=16, help="Minibatch size", type=int)
parser.add_argument("--train_to_sample_ratio", default=1, type=float)
parser.add_argument("--n_hid", default=256, type=int)
parser.add_argument("--n_layers", default=2, type=int)
parser.add_argument("--n_train_steps", default=40000, type=int)
parser.add_argument("--num_empirical_loss", default=200000, type=int,
                    help="Number of samples used to compute the empirical distribution loss")
# Env
parser.add_argument('--func', default='corners')
parser.add_argument("--horizon", default=8, type=int)
parser.add_argument("--ndim", default=4, type=int)

# MCMC
parser.add_argument("--bufsize", default=16, help="MCMC buffer size", type=int)

parser.add_argument("--bootstrap_tau", default=0., type=float)
parser.add_argument("--clip_grad_norm", default=1.0, type=float)

# DAC
parser.add_argument("--record_gail", default=False, type=lambda x: (str(x).lower() == 'true'))
parser.add_argument("--gail_epochs", default=5000, type=int)
parser.add_argument("--n_ensemble", default=10, type=int)
parser.add_argument("--ensemble", default=False, type=lambda x: (str(x).lower() == 'true'))
parser.add_argument("--disc_lr", default=3e-5, type=float)
parser.add_argument("--actor_lr", default=1e-5, type=float)
parser.add_argument("--alpha_multiplier", default=1, type=float)
parser.add_argument("--num_per_bin", default=100, type=int)
parser.add_argument("--correct_coef", default=1, type=float)
parser.add_argument("--sigma_coef", default=5, type=float)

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
tl = lambda x: to_tensor(x, dtype=torch.long, device=_dev[0])

def set_device(dev):
    _dev[0] = dev

def func_corners(x):
    ax = abs(x)
    return (ax > 0.5).prod(-1) * 0.5 + ((ax < 0.8) * (ax > 0.6)).prod(-1) * 2 + 1e-3

def set_seed(
    seed: int, deterministic_torch: bool = False
):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    # torch_geometric.seed_everything(seed)
    if hasattr(torch, 'use_deterministic_algorithms'):
        torch.use_deterministic_algorithms(True)
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':16:8'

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
        self.allow_backward = allow_backward  # If true then this is a
                                              # MCMC ergodic env,
                                              # otherwise a DAG
        self._true_density = None


    def obs(self, s=None):
        s = torch.as_tensor(self._state if s is None else s, dtype=torch.int32, device = _dev[0])
        z = torch.zeros((self.horizon * self.ndim), dtype=torch.float32, device = _dev[0])
        # print('s is',s, len(s))
        z[np.arange(len(s)) * self.horizon + s.cpu().numpy()] = 1
        return z
    
    def obs2s(self, obs):
        return torch.argmax(obs.reshape((self.ndim, self.horizon)), 1)

    def s2x(self, s):
        return (self.obs(s).reshape((self.ndim, self.horizon)) * self.xspace[None, :]).sum(1)
    
    # [1, 6, 3] -> [1, -1, 0]
    # 1 or -1 means in mode, 0 means not in mode
    def s2mode(self, s):
        ret = torch.as_tensor([0] * self.ndim, dtype=torch.int32, device = _dev[0])
        x = self.s2x(s)
        ret += torch.as_tensor((x > 0.6) * (x < 0.8), dtype=torch.int32, device = _dev[0])
        ret += -1 * torch.as_tensor((x > -0.8) * (x < -0.6), dtype=torch.int32, device = _dev[0])
        return ret

    def reset(self):
        self._state = torch.as_tensor([0] * self.ndim, dtype=torch.int32, device = _dev[0]) 
        self._step = 0
        return self.obs(), self.func(self.s2x(self._state)), self._state

    def parent_transitions(self, s, used_stop_action):
        if used_stop_action:
            return [self.obs(s)], [self.ndim]
        parents = []
        actions = []
        for i in range(self.ndim):
            if s[i] > 0:
                sp = s + 0
                sp[i] -= 1
                if sp.max() == self.horizon-1: # can't have a terminal parent
                    continue
                parents += [self.obs(sp)]
                actions += [i]
        return parents, actions

    def step(self, a, s=None):
        if self.allow_backward:
            return self.step_chain(a, s)
        return self.step_dag(a, s)

    def step_dag(self, a, s=None):
        _s = s
        s = (self._state if s is None else s) + 0
        if a < self.ndim:
            s[a] += 1

        done = s.max() >= self.horizon - 1 or a == self.ndim
        if _s is None:
            self._state = s
            self._step += 1
        return self.obs(s), 0 if not done else self.func(self.s2x(s)), done, s

    def step_chain(self, a, s=None):
        _s = s
        s = (self._state if s is None else s) + 0
        sc = s + 0
        if a < self.ndim:
            s[a] = min(s[a]+1, self.horizon-1)
        if a >= self.ndim:
            s[a-self.ndim] = max(s[a-self.ndim]-1,0)

        reverse_a = ((a + self.ndim) % (2 * self.ndim)) if any(sc != s) else a

        if _s is None:
            self._state = s
            self._step += 1
        return self.obs(s), self.func(self.s2x(s)), s, reverse_a

    def true_density(self):
        if self._true_density is not None:  
            return self._true_density
        all_int_states = torch.as_tensor(list(itertools.product(*[list(range(self.horizon))]*self.ndim)), dtype=torch.int32, device = _dev[0])
        state_mask = torch.tensor([len(self.parent_transitions(s, False)[0]) > 0 or sum(s) == 0
                               for s in all_int_states])
        all_xs = (all_int_states.to(torch.float32) / (self.horizon-1) *
                  (self.xspace[-1] - self.xspace[0]) + self.xspace[0])
        traj_rewards = self.func(all_xs)[state_mask]
        self._true_density = (traj_rewards / traj_rewards.sum(),
                              list(map(tuple,all_int_states[state_mask].cpu().numpy())),
                              traj_rewards)
        return self._true_density

# def make_mlp(l, act=nn.LeakyReLU(), tail=[]):
#     """makes an MLP with no top layer activation and layer normalization"""
#     layers = []
#     for n, (i, o) in enumerate(zip(l, l[1:])):
#         layers.append(nn.Linear(i, o))
#         # Add LayerNorm to hidden layers only
#         if n < len(l) - 2:
#             layers.append(nn.LayerNorm(o))
#         # Add activation to hidden layers only
#         if n < len(l) - 2:
#             layers.append(act)
    
#     # Add tail layers at the end
#     layers += tail
    
#     return nn.Sequential(*layers)

def make_mlp(l, act=nn.LeakyReLU(), tail=[]):
    """makes an MLP with no top layer activation"""
    return nn.Sequential(*(sum(
        [[nn.Linear(i, o)] + ([act] if n < len(l)-2 else [])
         for n, (i, o) in enumerate(zip(l, l[1:]))], []) + tail))

class ReplayBuffer:
    def __init__(self, args, env):
        self.buf = []
        self.env = env
        self.num_per_bin = args.num_per_bin
        self.device = torch.device(args.device)
        self.gail=None

    def load_data(self, data, args, data2=None, expert_ratio=1.0):
        self.buf = data
        self.correct_coef = args.correct_coef
        self.trajs = []
        cur_traj = [[] for _ in range(16)]
        cur_done = [False for _ in range(16)]
        idx = 0
        while idx <= min(len(data)-1, args.replay_size * expert_ratio):
            while(cur_done != [True for _ in range(16)]):
                for j in range(16):
                    if cur_done[j]:
                        continue
                    if cur_traj[j] != []:
                        if not torch.equal(self.buf[cur_traj[j][-1]][3], self.buf[idx][0]):
                            print("Trajectory Error")
                            print(self.buf[cur_traj[j][-1]][3], self.buf[idx][0]);input()
                    cur_traj[j].append(idx)
                    if self.buf[idx][4]:
                        cur_done[j] = True
                        cur_traj[j] = [cur_traj[j], self.buf[idx][2].item()]
                    idx += 1
            self.trajs.extend(cur_traj)
            cur_traj = [[] for _ in range(16)]
            cur_done = [False for _ in range(16)]
        self.trajs, self.traj_rewards = zip(*self.trajs)
        self.trajs = list(self.trajs)
        self.traj_rewards = np.array(self.traj_rewards)
        self.end_to_idx = {}
        self.end_to_reward = {}
        self.reward_to_count = {}
        self.terminal_reward_count = {}
        for i in range(len(self.trajs)):
            end_state = self.buf[self.trajs[i][-1]][3][0].tolist()
            end_state = tuple(end_state)
            if end_state not in self.end_to_idx:
                self.end_to_idx[end_state] = []
                self.end_to_reward[end_state] = 0
                if self.traj_rewards[i] not in self.terminal_reward_count:
                    self.terminal_reward_count[self.traj_rewards[i]] = 1
                else:
                    self.terminal_reward_count[self.traj_rewards[i]] += 1
            if self.traj_rewards[i] not in self.reward_to_count:
                self.reward_to_count[self.traj_rewards[i]] = 0
            self.end_to_idx[end_state].append(i)
            if self.end_to_reward[end_state] != 0 and self.traj_rewards[i] != self.end_to_reward[end_state]:
                print("Reward Error");input()
            self.end_to_reward[end_state] = self.traj_rewards[i]
            self.reward_to_count[self.traj_rewards[i]] += 1
        self.buf = self.buf[:idx]
        if data2 is not None:
            buf2 = data2
            trajs2 = []
            cur_traj2 = [[] for _ in range(16)]
            cur_done2 = [False for _ in range(16)]
            idx2 = 0
            while idx2 <= min(len(data2)-1, args.replay_size * (1-expert_ratio)):
                while(cur_done2 != [True for _ in range(16)]):
                    for j in range(16):
                        if cur_done2[j]:
                            continue
                        if cur_traj2[j] != []:
                            if not torch.equal(buf2[cur_traj2[j][-1]][3], buf2[idx2][0]):
                                print("Trajectory Error")
                                print(buf2[cur_traj2[j][-1]][3], buf2[idx2][0]);input()
                        cur_traj2[j].append(idx2)
                        if buf2[idx2][4]:
                            cur_done2[j] = True
                            cur_traj2[j] = [cur_traj2[j], buf2[idx2][2].item()]
                        idx2 += 1
                trajs2.extend(cur_traj2)
                cur_traj2 = [[] for _ in range(16)]
                cur_done2 = [False for _ in range(16)]
            trajs2, traj_rewards2 = zip(*trajs2)
            trajs2 = list(trajs2)
            traj_rewards2 = np.array(traj_rewards2)
            for i in range(len(trajs2)):
                end_state = buf2[trajs2[i][-1]][3][0].tolist()
                end_state = tuple(end_state)
                if end_state not in self.end_to_idx:
                    self.end_to_idx[end_state] = []
                    self.end_to_reward[end_state] = 0
                    if traj_rewards2[i] not in self.terminal_reward_count:
                        self.terminal_reward_count[traj_rewards2[i]] = 1
                    else:
                        self.terminal_reward_count[traj_rewards2[i]] += 1
                if traj_rewards2[i] not in self.reward_to_count:
                    self.reward_to_count[traj_rewards2[i]] = 0
                self.end_to_idx[end_state].append(i+len(self.trajs))
                if self.end_to_reward[end_state] != 0 and traj_rewards2[i] != self.end_to_reward[end_state]:
                    print("Reward Error");input()
                self.end_to_reward[end_state] = traj_rewards2[i]
                self.reward_to_count[traj_rewards2[i]] += 1
            buf2 = buf2[:idx2]
            self.trajs.extend([[idx+len(self.buf) for idx in traj] for traj in trajs2])
            self.traj_rewards = np.concatenate([self.traj_rewards, traj_rewards2])  # 也扩展traj_rewards
            self.buf = self.buf + buf2
            if '8^2' in args.dataType:
                torch.save(self.buf, args.dataType)
            
        print(len(self.end_to_reward))
        print(self.terminal_reward_count)
        print(self.reward_to_count)
        print(len(self.trajs))

    def sample_trajs(self, traj_size, training=False):
        result = []
        end_states = []
        end_rewards = []
        for _ in range(traj_size):
            keys = list(self.end_to_reward.keys())
            values = np.array([self.end_to_reward[k] for k in keys])**self.correct_coef
            probabilities = values / np.sum(values)
            
            selected_idx = np.random.choice(len(keys), p=probabilities)
            end_state = keys[selected_idx]
            if not training:
                traj_idx = np.random.choice(self.end_to_idx[end_state])
                result.append([self.buf[i] for i in self.trajs[traj_idx]])
            else:
                end_states.append(np.array(end_state))
                end_rewards.append(self.end_to_reward[end_state])
        if training:
            result = self.generate_backward_batch(end_rewards, end_states)
        return result

    def sample(self, sample_size, training=False):

        if not len(self.buf): 
            return []
        
        result = []
        while len(result) < sample_size//16:
            sampled_trajs = self.sample_trajs(sample_size//16-len(result), training)
            for i in range(len(sampled_trajs)):
                result.extend(sampled_trajs[i])
        
        return result
    
    def generate_backward_batch(self, rewards, states):
        # 将状态转换为tensor
        states_tensor = torch.stack([torch.as_tensor(s, dtype=torch.int8, device=_dev[0]) for s in states])
        states_obs = torch.stack([self.env.obs2s(s) for s in states_tensor])
        
        # 初始化结果列表
        all_trajs = [[] for _ in range(len(states))]
        active_mask = torch.ones(len(states), dtype=torch.bool, device=_dev[0])
        early_stop_mask = torch.zeros(len(states), dtype=torch.bool, device=_dev[0])
        used_stop_action = states_obs.max(dim=1)[0] < self.env.horizon - 1
        end = True
        
        while active_mask.any():
            # 获取当前活跃状态
            active_states = states_obs[active_mask]
            old_active_mask = active_mask.clone()
            if end:
                active_rewards = [r for i, r in enumerate(rewards) if active_mask[i]]
            else:
                active_rewards = [0 for _ in range(active_states.shape[0])]
            
            # 对每个活跃状态获取父状态和动作
            all_parents = []
            all_actions = []
            for i, (s, stop) in enumerate(zip(active_states, used_stop_action)):
                parents, actions = self.env.parent_transitions(s, stop)
                all_parents.append(parents)
                all_actions.append(actions)
            
            # 处理非停止动作的情况
            non_stop_mask = ~used_stop_action
            if non_stop_mask.any():
                # 收集所有父状态
                parent_states = []
                parent_actions = []
                for i in range(len(active_states)):
                    if non_stop_mask[i]:
                        parent_states.extend(all_parents[i])
                        parent_actions.extend(all_actions[i])
                
                if parent_states:  # 如果有父状态需要处理
                    # 批量计算imitation_reward
                    s_obs = torch.stack(parent_states).to(self.device)
                    a = torch.nn.functional.one_hot(torch.tensor(parent_actions, device=self.device), 
                                                  num_classes=self.env.ndim+1)
                    reward = self.gail.imitation_reward(s_obs, a)
                    reward = reward.view(-1)
                    reward_mask = self.gail.good_reward(reward)
                    reward[~reward_mask] = -torch.tensor(1000, device=self.device)
                    
                    # 为每个状态选择动作
                    start_idx = 0
                    for i in range(len(active_states)):
                        if non_stop_mask[i]:
                            num_parents = len(all_parents[i])
                            state_rewards = reward[start_idx:start_idx + num_parents]
                            if torch.all(state_rewards <= -999):
                                active_mask[old_active_mask.nonzero().squeeze(-1)[i]] = False
                                early_stop_mask[old_active_mask.nonzero().squeeze(-1)[i]] = True
                                start_idx += num_parents
                                continue
                            j = torch.multinomial(torch.softmax(state_rewards, dim=-1), 1).item()
                            a = all_actions[i][j]
                            old_state_obs = states_obs.clone()
                            states_obs[old_active_mask.nonzero().squeeze(-1)[i], a] -= 1
                            
                            # 记录轨迹
                            all_trajs[old_active_mask.nonzero().squeeze(-1)[i]].append([
                                tf(i) for i in ([self.env.obs(states_obs[old_active_mask][i])], 
                                               [a], 
                                               [active_rewards[i]], 
                                               [self.env.obs(old_state_obs[old_active_mask][i])], 
                                               [end])
                            ])
                            start_idx += num_parents
            
            # 处理停止动作的情况
            stop_mask = used_stop_action
            if stop_mask.any():
                for i in range(len(active_states)):
                    if stop_mask[i]:
                        all_trajs[old_active_mask.nonzero().squeeze(-1)[i]].append([
                            tf(i) for i in ([self.env.obs(states_obs[old_active_mask][i])], 
                                           [self.env.ndim], 
                                           [active_rewards[i]], 
                                           [self.env.obs(states_obs[old_active_mask][i])], 
                                           [True])  # 停止状态时done为True
                        ])
            
            # 更新活跃状态掩码
            active_mask = (states_obs.sum(dim=1) > 0) & active_mask
            used_stop_action = torch.zeros_like(active_mask).bool()
            end = False
            # print(states_obs, active_mask);input()

        return [traj for i, traj in enumerate(all_trajs) if not early_stop_mask[i]]

class NewReplayBuffer:
    """新的ReplayBuffer，支持定向外围路径的逆向轨迹采样"""
    
    def __init__(self, args, env):
        self.env = env
        self.device = torch.device(args.device)
        self.args = args
        self.backward_data = []  # 存储逆向采样的数据（单个步骤列表）
        self.backward_trajs = []  # 存储轨迹格式的数据（轨迹列表）
        self.end_to_idx = {}  # end state到轨迹索引的映射
        self.end_to_reward = {}  # end state到奖励的映射
        self.correct_coef = 1.0  # 奖励修正系数
        self.data_loaded = False
        self.gail = None  # 用于兼容原有接口
        
    def _get_original_dataset_name(self, backward_name):
        """根据backward数据集名称推导出原始数据集名称"""
        if backward_name.endswith('_backward_target.pt'):
            return backward_name[:-19] + '.pt'  # 移除'_backward_target.pt'，加上'.pt'
        else:
            raise ValueError(f"Invalid backward dataset name format: {backward_name}")
    
    def _parse_datatype_for_original_replay(self, backward_datatype):
        """解析dataType，确定如何加载原始ReplayBuffer"""
        original_name = self._get_original_dataset_name(backward_datatype)
        
        if 'mixed' in original_name:
            return 'mixed', original_name
        else:
            return 'single', original_name
    
    def _generate_targeted_backward_trajectories(self, original_replay_buffer):
        """使用定向策略生成逆向轨迹，为原数据集中的每个轨迹生成沿外围路径的轨迹"""
        print(f"正在为原数据集中的 {len(original_replay_buffer.trajs)} 条轨迹生成定向外围逆向轨迹...")
        
        # 复制奖励修正系数
        self.correct_coef = original_replay_buffer.correct_coef
        
        all_steps = []  # 所有步骤的列表
        all_trajs = []  # 轨迹列表
        
        # 为原数据集中的每条轨迹生成对应的uniform轨迹
        for traj_idx, orig_traj_indices in enumerate(original_replay_buffer.trajs):
            # 显示进度
            if traj_idx % 100 == 0:
                print(f"  进度: {traj_idx}/{len(original_replay_buffer.trajs)} ({traj_idx/len(original_replay_buffer.trajs)*100:.1f}%)")
            
            # 获取原轨迹的end state和reward
            last_step_idx = orig_traj_indices[-1]
            last_step = original_replay_buffer.buf[last_step_idx]
            end_state = last_step[3][0]  # next_obs，这是观察格式
            end_reward = original_replay_buffer.traj_rewards[traj_idx]
            
            # 从end state开始定向逆向采样外围轨迹
            traj = self._sample_targeted_backward_trajectory(end_state, end_reward)
            if traj:  # 只有成功生成的轨迹才添加
                # 记录轨迹及其end state信息
                actual_traj_idx = len(all_trajs)  # 使用实际的轨迹索引
                all_trajs.append(traj)
                all_steps.extend(traj)
                
                # 更新end_to_idx和end_to_reward映射
                end_state_tuple = tuple(end_state.tolist()) if torch.is_tensor(end_state) else tuple(end_state)
                if end_state_tuple not in self.end_to_idx:
                    self.end_to_idx[end_state_tuple] = []
                    self.end_to_reward[end_state_tuple] = end_reward
                self.end_to_idx[end_state_tuple].append(actual_traj_idx)
        
        return all_steps, all_trajs
    
    def _sample_targeted_backward_trajectory(self, end_state, end_reward):
        """从给定的end state开始，使用定向策略逆向采样外围轨迹"""
        # end_state是观察格式，需要转换为状态索引格式
        end_obs = torch.as_tensor(end_state, dtype=torch.float32, device=self.device)
        current_state = self.env.obs2s(end_obs)
        
        traj = []
        used_stop_action = current_state.max() < self.env.horizon - 1
        is_terminal = True
        
        while current_state.sum() > 0:  # 直到回到初始状态
            # 获取当前状态的所有可能父状态
            if used_stop_action and is_terminal:
                # 对于终端状态，添加停止动作的转移
                current_obs = self.env.obs(current_state)
                traj.append([
                    tf([current_obs]),
                    tf([self.env.ndim]),  # 停止动作
                    tf([end_reward if is_terminal else 0]),
                    tf([current_obs]),
                    tf([True])  # done=True for terminal state
                ])
                used_stop_action = False
                is_terminal = False
                continue
            
            parents, actions = self.env.parent_transitions(current_state, False)
            
            if not parents:  # 没有父状态，说明已到达初始状态
                break
            
            # 定向选择：沿外围路径回到原点
            selected_idx = self._select_peripheral_action(current_state, parents, actions)
            parent_obs = parents[selected_idx]
            action = actions[selected_idx]
            
            # 构造转移数据
            current_obs = self.env.obs(current_state)
            traj.append([
                tf([parent_obs]),
                tf([action]),
                tf([0]),  # 中间状态奖励为0
                tf([current_obs]),
                tf([is_terminal])  # done=False for intermediate states
            ])
            
            # 更新当前状态为选中的父状态
            current_state = self.env.obs2s(parent_obs)
            used_stop_action = False
            is_terminal = False
        
        # 反转轨迹（因为是逆向生成的）
        return list(reversed(traj))
    
    def _select_peripheral_action(self, current_state, parents, actions):
        """选择外围路径的动作：优先减少坐标较小的维度（沿外围路径）"""
        # 将当前状态转换为坐标
        coords = current_state.cpu().numpy()
        
        # 找到坐标值最小的非零维度（优先级最高）
        non_zero_coords = [(i, coord) for i, coord in enumerate(coords) if coord > 0]
        if not non_zero_coords:
            # 所有坐标都是0，随机选择
            raise ValueError("所有坐标都是0，无法选择外围路径")
        
        # 按坐标值从小到大排序，优先减少较小的坐标
        sorted_coords = sorted(non_zero_coords, key=lambda x: x[1])
        
        # 在所有可能的动作中，优先选择减少最小坐标维度的动作
        for coord_idx, coord_val in sorted_coords:
            preferred_actions = [i for i, action in enumerate(actions) if action == coord_idx]
            if preferred_actions:
                return np.random.choice(preferred_actions)
        
        # 最后备用：随机选择
        return np.random.choice(len(parents))
    
    def load_data(self, args):
        """加载数据：如果有backward数据集则直接加载，否则从原始数据集生成新的"""
        backward_dataset_name = args.dataType  # dataType直接就是backward数据集名称
        
        if os.path.exists(backward_dataset_name):
            print(f"加载现有的backward数据集: {backward_dataset_name}")
            loaded_data = torch.load(backward_dataset_name, weights_only=False)
            
            self.backward_data = loaded_data['backward_data']
            self.backward_trajs = loaded_data['backward_trajs']
            self.end_to_idx = loaded_data['end_to_idx']
            self.end_to_reward = loaded_data['end_to_reward']
            self.correct_coef = loaded_data['correct_coef']
        else:
            print(f"未找到backward数据集 {backward_dataset_name}，正在生成...")
            
            # 解析dataType，获取原始数据集信息
            dataset_type, original_name = self._parse_datatype_for_original_replay(backward_dataset_name)
            
            # 先使用原始ReplayBuffer加载数据
            original_replay = ReplayBuffer(args, self.env)
            
            if dataset_type == 'single':
                loaded_data = torch.load(original_name, weights_only=False)
                original_replay.load_data(loaded_data, args)
            else:  # mixed
                if args.ndim == 4 and args.horizon == 8:
                    loaded_data1 = torch.load('expert.pt', weights_only=False)
                    loaded_data2 = torch.load('random.pt', weights_only=False)
                    original_replay.load_data(loaded_data1, args, loaded_data2, args.expert_ratio)
                else:
                    loaded_data1 = torch.load(f'expert_{args.horizon}^{args.ndim}.pt', weights_only=False)
                    loaded_data2 = torch.load(f'random_{args.horizon}^{args.ndim}.pt', weights_only=False)
                    original_replay.load_data(loaded_data1, args, loaded_data2, args.expert_ratio)
            
            # 为原数据集中的每条轨迹生成定向外围逆向轨迹
            self.backward_data, self.backward_trajs = self._generate_targeted_backward_trajectories(original_replay)
            
            # 保存生成的数据集
            save_data = {
                'backward_data': self.backward_data,
                'backward_trajs': self.backward_trajs,
                'end_to_idx': self.end_to_idx,
                'end_to_reward': self.end_to_reward,
                'correct_coef': self.correct_coef
            }
            print(f"保存backward数据集到: {backward_dataset_name}")
            torch.save(save_data, backward_dataset_name)
        
        # 根据args.replay_size限制加载的样本数量
        if len(self.backward_data) > args.replay_size:
            print(f"样本数 {len(self.backward_data)} 超过 replay_size {args.replay_size}，进行截取...")
            
            # 打乱轨迹顺序以确保mixed数据集的平衡性
            traj_indices = list(range(len(self.backward_trajs)))
            np.random.shuffle(traj_indices)
            print(f"打乱轨迹顺序以确保数据平衡性")
            
            # 按轨迹逐个加载，直到接近但不超过replay_size
            limited_data = []
            limited_trajs = []
            limited_end_to_idx = {}
            limited_end_to_reward = {}
            
            for i, traj_idx in enumerate(traj_indices):
                traj = self.backward_trajs[traj_idx]
                # 如果加载这个轨迹后会超过replay_size，检查是否要加载
                if len(limited_data) + len(traj) > args.replay_size:
                    # 如果当前已经有一些数据，就停止加载
                    if len(limited_data) > 0:
                        break
                    # 如果还没有数据，就加载这个轨迹（即使超过limit）
                
                # 加载这个轨迹
                limited_trajs.append(traj)
                limited_data.extend(traj)
                
                # 更新end_to_idx和end_to_reward映射
                # 找到这个轨迹对应的end_state
                for end_state, original_traj_indices in self.end_to_idx.items():
                    if traj_idx in original_traj_indices:
                        if end_state not in limited_end_to_idx:
                            limited_end_to_idx[end_state] = []
                            limited_end_to_reward[end_state] = self.end_to_reward[end_state]
                        # 使用新的轨迹索引
                        limited_end_to_idx[end_state].append(len(limited_trajs) - 1)
                        break
            
            # 更新数据
            self.backward_data = limited_data
            self.backward_trajs = limited_trajs
            self.end_to_idx = limited_end_to_idx
            self.end_to_reward = limited_end_to_reward
            
            print(f"截取后：{len(self.backward_trajs)} 条轨迹，{len(self.backward_data)} 个样本")
        
        self.data_loaded = True
        print(f"NewReplayBuffer加载完成，包含 {len(self.backward_trajs)} 条轨迹，{len(self.backward_data)} 个样本")
    
    def sample_trajs(self, traj_size, training=False):
        """采样轨迹，与原始ReplayBuffer的sample_trajs方法兼容"""
        if not self.data_loaded:
            return []
            
        result = []
        end_states = []
        end_rewards = []
        
        for _ in range(traj_size):
            # 按奖励分布采样end state（训练和非训练模式都一样）
            keys = list(self.end_to_reward.keys())
            values = np.array([self.end_to_reward[k] for k in keys])**self.correct_coef
            probabilities = values / np.sum(values)
            
            selected_idx = np.random.choice(len(keys), p=probabilities)
            end_state = keys[selected_idx]
            
            if not training:
                # 非训练模式：直接返回预生成的轨迹
                traj_idx = np.random.choice(self.end_to_idx[end_state])
                result.append(self.backward_trajs[traj_idx])
            else:
                # 训练模式：收集end_states和rewards，后续调用generate_backward_batch
                end_states.append(np.array(end_state))
                end_rewards.append(self.end_to_reward[end_state])
        
        if training:
            # 训练模式下，使用GAIL的reward进行采样（与原始ReplayBuffer完全一致）
            result = self.generate_backward_batch(end_rewards, end_states)
        
        return result
    
    def generate_backward_batch(self, rewards, states):
        """使用GAIL的reward生成逆向批次，与原始ReplayBuffer完全一致"""
        # 将状态转换为tensor
        states_tensor = torch.stack([torch.as_tensor(s, dtype=torch.int8, device=self.device) for s in states])
        states_obs = torch.stack([self.env.obs2s(torch.as_tensor(s, dtype=torch.float32, device=self.device)) for s in states_tensor])
        
        # 初始化结果列表
        all_trajs = [[] for _ in range(len(states))]
        active_mask = torch.ones(len(states), dtype=torch.bool, device=self.device)
        early_stop_mask = torch.zeros(len(states), dtype=torch.bool, device=self.device)
        used_stop_action = states_obs.max(dim=1)[0] < self.env.horizon - 1
        end = True
        
        while active_mask.any():
            # 获取当前活跃状态
            active_states = states_obs[active_mask]
            old_active_mask = active_mask.clone()
            if end:
                active_rewards = [r for i, r in enumerate(rewards) if active_mask[i]]
            else:
                active_rewards = [0 for _ in range(active_states.shape[0])]
            
            # 对每个活跃状态获取父状态和动作
            all_parents = []
            all_actions = []
            for i, (s, stop) in enumerate(zip(active_states, used_stop_action)):
                parents, actions = self.env.parent_transitions(s, stop)
                all_parents.append(parents)
                all_actions.append(actions)
            
            # 处理非停止动作的情况
            non_stop_mask = ~used_stop_action
            if non_stop_mask.any():
                # 收集所有父状态
                parent_states = []
                parent_actions = []
                for i in range(len(active_states)):
                    if non_stop_mask[i]:
                        parent_states.extend(all_parents[i])
                        parent_actions.extend(all_actions[i])
                
                if parent_states:  # 如果有父状态需要处理
                    # 批量计算imitation_reward（使用GAIL）
                    s_obs = torch.stack(parent_states).to(self.device)
                    a = torch.nn.functional.one_hot(torch.tensor(parent_actions, device=self.device), 
                                                  num_classes=self.env.ndim+1)
                    reward = self.gail.imitation_reward(s_obs, a)
                    reward = reward.view(-1)
                    reward_mask = self.gail.good_reward(reward)
                    reward[~reward_mask] = -torch.tensor(1000, device=self.device)
                    
                    # 为每个状态选择动作
                    start_idx = 0
                    for i in range(len(active_states)):
                        if non_stop_mask[i]:
                            num_parents = len(all_parents[i])
                            state_rewards = reward[start_idx:start_idx + num_parents]
                            if torch.all(state_rewards <= -999):
                                active_mask[old_active_mask.nonzero().squeeze(-1)[i]] = False
                                early_stop_mask[old_active_mask.nonzero().squeeze(-1)[i]] = True
                                start_idx += num_parents
                                continue
                            j = torch.multinomial(torch.softmax(state_rewards, dim=-1), 1).item()
                            a = all_actions[i][j]
                            old_state_obs = states_obs.clone()
                            states_obs[old_active_mask.nonzero().squeeze(-1)[i], a] -= 1
                            
                            # 记录轨迹
                            all_trajs[old_active_mask.nonzero().squeeze(-1)[i]].append([
                                tf([self.env.obs(states_obs[old_active_mask.nonzero().squeeze(-1)[i]])]),
                                tf([a]),
                                tf([active_rewards[i]]),
                                tf([self.env.obs(old_state_obs[old_active_mask.nonzero().squeeze(-1)[i]])]),
                                tf([end])
                            ])
                            start_idx += num_parents
            
            # 处理停止动作的情况
            stop_mask = used_stop_action
            if stop_mask.any():
                for i in range(len(active_states)):
                    if stop_mask[i]:
                        all_trajs[old_active_mask.nonzero().squeeze(-1)[i]].append([
                            tf([self.env.obs(states_obs[old_active_mask.nonzero().squeeze(-1)[i]])]),
                            tf([self.env.ndim]),
                            tf([active_rewards[i]]),
                            tf([self.env.obs(states_obs[old_active_mask.nonzero().squeeze(-1)[i]])]),
                            tf([True])  # 停止状态时done为True
                        ])
            
            # 更新活跃状态掩码
            active_mask = (states_obs.sum(dim=1) > 0) & active_mask
            used_stop_action = torch.zeros_like(active_mask).bool()
            end = False

        return [traj for i, traj in enumerate(all_trajs) if not early_stop_mask[i]]
    
    def sample(self, sample_size, training=False):
        """采样数据，与原始ReplayBuffer的sample方法完全兼容
        
        Args:
            sample_size: 需要采样的数据量
            training: 训练模式标志
        
        Returns:
            采样的数据列表，每个元素是一个转移步骤 [obs, action, reward, next_obs, done]
        """
        if not self.data_loaded or not self.backward_trajs:
            return []
        
        result = []
        while len(result) < sample_size//16:
            sampled_trajs = self.sample_trajs(sample_size//16-len(result), training)
            for i in range(len(sampled_trajs)):
                result.extend(sampled_trajs[i])
        
        return result

class MixedReplayBuffer:
    def __init__(self, args, env):
        self.buf = []
        self.env = env
        self.expert_ratio = args.expert_ratio

    def load_data(self, expert_data, random_data, args):
        if len(expert_data) > args.replay_size * self.expert_ratio:
            expert_data = expert_data[-int(args.replay_size * self.expert_ratio):]
        if len(random_data) > args.replay_size * (1-self.expert_ratio):
            random_data = random_data[-int(args.replay_size * (1-self.expert_ratio)):]
        args.replay_size = len(expert_data) + len(random_data)
        self.buf = expert_data + random_data
        
    def sample(self, sample_size):
        if not len(self.buf): 
            return []
        idxs = np.random.randint(0, len(self.buf), sample_size)
        result = [self.buf[i] for i in idxs]
        return result

class DAC:
    def __init__(self, args, replay, env):
        self.replay=replay
        self.device=torch.device(args.device)
        self.actor=make_mlp([args.horizon * args.ndim] +
                              [args.n_hid] * args.n_layers +
                              [args.ndim+1]).to(self.device)
        self.discriminator=nn.Sequential(
                    make_mlp([args.horizon * args.ndim + args.ndim + 1] +
                            [args.n_hid] * args.n_layers +
                            [1]),
                    nn.Sigmoid()
                ).to(self.device)
        # self.discriminator_ensemble = []
        self.discriminator_opt = torch.optim.Adam(self.discriminator.parameters(), lr=args.disc_lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=args.actor_lr)
        self.env = env
        self.discriminators = []
        self.ensemble = args.ensemble
        self.empirical_reward = None
        self.sigma_coef = args.sigma_coef
    def train(self, args):
        ensemble_step = args.gail_epochs // args.n_ensemble
        # wandb.init(project="train_DAC", config=args)
        for i in range(args.gail_epochs+1):
            batch = self.replay.sample(args.mbsize*16)
            s, a, r, sp, done = map(lambda x: torch.cat(x).to(self.device), zip(*batch))
            a = torch.nn.functional.one_hot(a.long(), num_classes=self.env.ndim+1).to(self.device)
        
            self.discriminator.train()

            with torch.no_grad():
                a_sampled = Categorical(logits=self.actor(s)).sample()
                a_sampled = torch.nn.functional.one_hot(a_sampled.long(), num_classes=self.env.ndim+1)
            
            expert_sa = torch.cat([s, a], dim=-1)
            gen_sa = torch.cat([s, a_sampled], dim=-1)

            d_expert = self.discriminator(expert_sa)
            d_gen = self.discriminator(gen_sa)

            loss_d = - torch.log(d_expert+1e-5).mean() - torch.log(1-d_gen+1e-5).mean()
            self.discriminator_opt.zero_grad()
            loss_d.backward()
            if args.clip_grad_norm > 0:
                discriminator_grad_norm = torch.nn.utils.clip_grad_norm_(self.discriminator.parameters(), args.clip_grad_norm)
            self.discriminator_opt.step()
            self.discriminator.eval()
            if i % ensemble_step == 0:
                self.discriminators.append(copy.deepcopy(self.discriminator))

            self.actor.train()
            actor_logits = self.actor(s)
            actor_logits = actor_logits - actor_logits.max(-1, keepdim=True).values
            # a_gen = torch.nn.functional.gumbel_softmax(logits=self.actor(s), hard=True, dim=-1)
            a_gen = torch.softmax(actor_logits, dim=-1)
            gen_sa = torch.cat([s, a_gen], dim=-1)

            for param in self.discriminator.parameters():
                param.requires_grad = False
            d_gen = self.discriminator(gen_sa)
            loss_a = torch.log((1 - d_gen+1e-5)/(d_gen+1e-5)).mean()
            self.actor_opt.zero_grad()
            loss_a.backward()
            if args.clip_grad_norm > 0:
                actor_grad_norm = torch.nn.utils.clip_grad_norm_(self.actor.parameters(), args.clip_grad_norm)
            self.actor_opt.step()
            self.actor.eval()
            for param in self.discriminator.parameters():
                param.requires_grad = True

            if args.record_gail and i % 20 == 0:
                logger.log({
                    "gail/discriminator_loss": loss_d.item(),
                    "gail/actor_loss": loss_a.item()
                }, step=i)
                if args.clip_grad_norm > 0:
                    logger.log({
                        "gail/discriminator_grad_norm": discriminator_grad_norm,
                        "gail/actor_grad_norm": actor_grad_norm
                    }, step=i)

        return loss_d.item(), loss_a.item()
    
    def imitation_reward(self, s, a):
        sa = torch.cat([s, a], dim=-1)
        if self.ensemble:
            dis_res = torch.stack([d(sa) for d in self.discriminators]).mean(0)
        else:
            dis_res = self.discriminators[-1](sa)
        return torch.log((dis_res+1e-5)/(1-dis_res+1e-5))
    
    def actor_forward(self, s):
        return self.actor(s)

    def save_model(self, path):
        torch.save({
            'actor': self.actor.state_dict(),
            'discriminators': [d.state_dict() for d in self.discriminators]
        }, path)

    def load_model(self, path):
        data = torch.load(path, weights_only=False)
        self.actor.load_state_dict(data['actor'])
        self.discriminators = []
        for sd in data['discriminators']:
            model = copy.deepcopy(self.discriminator).to(self.device)
            model.load_state_dict(sd)
            self.discriminators.append(model)

    def good_reward(self, r):
        return r > self.empirical_reward['gen'][0]-self.sigma_coef*self.empirical_reward['gen'][1]
    
    def forward_mask(self, s):
        # s.shape:(batch_size, self.env.horizon*self.env.ndim)
        s_repeat = torch.repeat_interleave(s, self.env.ndim+1, dim=0)
        a = torch.zeros((s.shape[0], self.env.ndim+1, self.env.ndim+1), device=self.device)
        a[:,...] = torch.eye(self.env.ndim+1, device=self.device)
        reward = self.imitation_reward(s_repeat, a.view(-1, self.env.ndim+1))
        reward = reward.view(s.shape[0], self.env.ndim+1)
        mask = self.good_reward(reward)
        s_read = torch.argmax(s.reshape((-1, self.env.ndim, self.env.horizon)), -1)
        rule_mask = s_read >= self.env.horizon-1
        rule_mask = torch.cat([rule_mask, torch.tensor([[False]]*s.shape[0], device=self.device)], dim=-1)
        mask[rule_mask] = False
        reward[rule_mask] = 0
        return mask, reward


    def parent_transitions(self, s, used_stop_action):
        # s.shape:(batch_size, self.env.ndim*self.env.horizon)
        # used_stop_action.shape: (batch_size,)
        s_read = torch.argmax(s.reshape((-1, self.env.ndim, self.env.horizon)), -1)
        sp_read = s_read.unsqueeze(1).repeat(1, self.env.ndim, 1)
        sp_read[:,...] -= torch.eye(self.env.ndim, device=self.device, dtype=torch.long)
        sp = torch.zeros((s.shape[0]*self.env.ndim, self.env.ndim*self.env.horizon), device=self.device)
        index = (torch.arange(self.env.ndim, device=self.device)*self.env.horizon).unsqueeze(0).repeat(s.shape[0]*self.env.ndim, 1) + sp_read.view(-1, self.env.ndim)
        row_idx = torch.arange(sp.shape[0], device=self.device).unsqueeze(1).expand(-1, index.size(1))
        sp[row_idx,index] = 1
        
        a = torch.zeros((s.shape[0], self.env.ndim, self.env.ndim+1), device=self.device)
        a[:,:,:-1] = torch.eye(self.env.ndim, device=self.device)
        
        reward = self.imitation_reward(sp, a.view(-1, self.env.ndim+1))
        reward = reward.view(s.shape[0], self.env.ndim)
        mask = self.good_reward(reward)
        rule_mask1 = s_read <= 0
        rule_mask2 = torch.max(sp_read, dim=-1)[0] == self.env.horizon-1
        rule_mask = rule_mask1 | rule_mask2
        mask[rule_mask] = False

        sp = sp.view(s.shape[0], self.env.ndim, self.env.horizon*self.env.ndim)
        p_a = []
        for i in range(s.shape[0]):
            if used_stop_action[i]:
                p_a.append([s[i].unsqueeze(0), torch.tensor([self.env.ndim], device=self.device)])
                continue
            p_a.append([sp[i][mask[i]], torch.tensor([j for j in range(self.env.ndim) if mask[i][j]], device=self.device)])
        return p_a
    
class Scalar(nn.Module):
    def __init__(self, init_value: float):
        super().__init__()
        self.constant = nn.Parameter(torch.tensor(init_value, dtype=torch.float32))

    def forward(self) -> nn.Parameter:
        return self.constant

class FlowNetAgent:
    def __init__(self, args, envs):
        self.model = make_mlp([args.horizon * args.ndim] +
                              [args.n_hid] * args.n_layers +
                              [args.ndim+1])
        self.model.to(args.device)
        self.device = args.device
        self.target = copy.deepcopy(self.model).to(args.device)
        self.envs = envs
        self.ndim = args.ndim
        self.tau = args.bootstrap_tau

        # 使用NewReplayBuffer替代原有的ReplayBuffer
        self.replay = NewReplayBuffer(args, envs[0])
        self.replay.load_data(args)

        self.gail = DAC(args, self.replay, envs[0])

    def parameters(self):
        return self.model.parameters()
    
    def sample_many(self, mbsize, all_visited):
        batch = []
        s = tf([i.reset()[0] for i in self.envs])
        done = [False] * mbsize
        while not all(done):
            # Note to self: this is ugly, ugly code
            with torch.no_grad():
                model_logits = self.model(s)
                mask = self.gail.forward_mask(s)[0]
                model_logits[~mask] = -tf([1000])
                acts = Categorical(logits=model_logits).sample()
            step = [i.step(a) for i,a in zip([e for d, e in zip(done, self.envs) if not d], acts)]
            # print('step',step,'mbsize',mbsize);input()
            p_a = [self.envs[0].parent_transitions(sp_state, a == self.ndim)
                   for a, (sp, r, done, sp_state) in zip(acts, step)]
            batch += [[tf(i) for i in (p, a, [r], [sp], [d])]
                      for (p, a), (sp, r, d, _) in zip(p_a, step)]
            c = count(0)
            m = {j:next(c) for j in range(mbsize) if not done[j]}
            done = [bool(d or step[m[i]][2]) for i, d in enumerate(done)]
            s = tf([i[0] for i in step if not i[2]])
            for (_, r, d, sp) in step:
                if d:
                    # print('sp is',tuple(sp));input()
                    if isinstance(sp, torch.Tensor):
                        sp = sp.cpu().numpy()
                    all_visited.append(tuple(sp))
        return batch
    
    def sample_replay(self, spsize):
        return self.replay.sample(spsize, training=True)

    def learn_from(self, batch):
        loginf = tf([1000])
        # parents, actions, r, sp, done = map(torch.cat, zip(*batch))
        _, a, r, sp, done = map(lambda x: torch.cat(x).to(_dev[0]), zip(*batch))
        p_a_beta = self.gail.parent_transitions(sp, a==self.ndim)
        parents_beta,actions_beta = map(torch.cat, zip(*p_a_beta))
        batch_idxs_beta = tl(sum([[i]*parents.shape[0] for i, (parents,_) in enumerate(p_a_beta)], []))

        parents_Qsa_beta = self.model(parents_beta)[torch.arange(parents_beta.shape[0]), actions_beta.long()]

        in_flow_beta = torch.log((torch.zeros((sp.shape[0],), device = self.device)+1e-5)
                            .index_add_(0, batch_idxs_beta, torch.exp(parents_Qsa_beta)))
        
        if self.tau > 0:
            with torch.no_grad(): next_q = self.target(sp)
        else:
            next_q = self.model(sp)
            # print('next_q is',next_q);input()
        mask = self.gail.forward_mask(sp)[0]
        next_qd_beta = next_q
        next_qd_beta[~mask] = -loginf
        next_qd_beta = next_qd_beta * (1-done).unsqueeze(1) + done.unsqueeze(1) * (-loginf)
        
        in_flow = in_flow_beta
        out_flow = torch.logsumexp(torch.cat([torch.log(r)[:, None], next_qd_beta], 1), 1)
        loss = (in_flow - out_flow).pow(2).mean()

        with torch.no_grad():
            term_loss = ((in_flow - out_flow) * done).pow(2).sum() / (done.sum() + 1e-20)
            flow_loss = ((in_flow - out_flow) * (1-done)).pow(2).sum() / ((1-done).sum() + 1e-20)

        if self.tau > 0:
            for a,b in zip(self.model.parameters(), self.target.parameters()):
                b.data.mul_(1-self.tau).add_(self.tau*a)

        return loss, term_loss, flow_loss
    
    def learn_imitation(self, args):
        save_path = args.save_path + ("/dac" if args.correct_coef == 0 else f"/dac-{args.correct_coef}")+f"_{args.dataType}_{args.horizon}^{args.ndim}_data-{args.replay_size}_epoch-{args.gail_epochs}"
        os.makedirs(save_path, exist_ok=True)
        model_path = save_path + f'/seed-{args.seed}.pt'
        if os.path.exists(model_path):
            self.gail.load_model(model_path)
            print('model loaded')
        else:
            self.gail.train(args)
            self.gail.save_model(model_path)
        self.test_imitation(args)
        if args.record_gail:
            print("DAC training done")
            exit()
    
    def test_imitation(self, args):
        batch = self.replay.sample(1024)
        temp_s, temp_a, _, _, _ = map(lambda x: torch.cat(x).to(_dev[0]), zip(*batch))
        temp_a = torch.nn.functional.one_hot(temp_a.long(), num_classes=args.ndim+1)
        act = self.gail.actor_forward(temp_s)
        act = act - act.max(-1, keepdim=True).values
        a_gen = torch.nn.functional.one_hot(torch.argmax(act, dim=-1), num_classes=args.ndim+1)
        a_test = torch.nn.functional.one_hot(torch.randint(0, args.ndim+1, (len(batch),)), num_classes=args.ndim+1).to(_dev[0])
        real_reward = self.gail.imitation_reward(temp_s, temp_a)
        gen_reward = self.gail.imitation_reward(temp_s, a_gen)
        test_reward = self.gail.imitation_reward(temp_s, a_test)
        self.gail.empirical_reward = \
            {'real': (real_reward.mean().item(), real_reward.std().item()),
            'gen': (gen_reward.mean().item(), gen_reward.std().item()),
            'random': (test_reward.mean().item(), test_reward.std().item())}
        
        if args.record_gail:
            print('real reward:', real_reward.mean().item(), real_reward.std().item())
            print('gen reward:', gen_reward.mean().item(), gen_reward.std().item())
            print('random reward:', test_reward.mean().item(), test_reward.std().item())
            
            batch = self.replay.sample(1024)
            temp_s, temp_a, _, temp_sp, _ = map(lambda x: torch.cat(x).to(_dev[0]), zip(*batch))
            formask, reward = self.gail.forward_mask(temp_s)
            p_a = self.gail.parent_transitions(temp_sp, temp_a==args.ndim)
            print("True actions good percentage:", torch.gather(formask, 1, temp_a.long().unsqueeze(1)).sum()/temp_s.shape[0])
            print("True parent good percentage:", [temp_a[i] in p_a[i][1] for i in range(temp_s.shape[0])].count(True)/temp_s.shape[0])
            print("All actions good percentage:", formask.sum()/(formask.shape[0]*formask.shape[1]))
            print("All parent good percentage:", sum([p[1].shape[0] for p in p_a])/(len(p_a)*args.ndim))
            print("True actions max percentage:", (reward.argmax(-1)==temp_a).sum()/temp_s.shape[0])
            print("True actions above-average percentage:", (torch.gather(reward, 1, temp_a.long().unsqueeze(1))>torch.mean(reward, dim=-1, keepdim=True)).sum()/temp_s.shape[0])

            save_path = args.save_path + ("/dac" if args.correct_coef == 0 else f"/dac-{args.correct_coef}")+f"_{args.dataType}_{args.horizon}^{args.ndim}_data-{args.replay_size}_epoch-{args.gail_epochs}"
            os.makedirs(save_path, exist_ok=True)
            model_info_path = save_path + f'/seed-{args.seed}.txt'
            with open(model_info_path, 'w') as f:
                f.write(f"Real reward: {real_reward.mean().item()} +/- {real_reward.std().item()}\n")
                f.write(f"Gen reward: {gen_reward.mean().item()} +/- {gen_reward.std().item()}\n")
                f.write(f"Random reward: {test_reward.mean().item()} +/- {test_reward.std().item()}\n")
                f.write(f"True actions good percentage: {torch.gather(formask, 1, temp_a.long().unsqueeze(1)).sum()/temp_s.shape[0]}\n")
                f.write(f"True parent good percentage: {[temp_a[i] in p_a[i][1] for i in range(temp_s.shape[0])].count(True)/temp_s.shape[0]}\n")
                f.write(f"All actions good percentage: {formask.sum()/(formask.shape[0]*formask.shape[1])}\n")
                f.write(f"All parent good percentage: {sum([p[1].shape[0] for p in p_a])/(len(p_a)*args.ndim)}\n")
                f.write(f"True actions max percentage: {(reward.argmax(-1)==temp_a).sum()/temp_s.shape[0]}\n")
                f.write(f"True actions above-average percentage: {(torch.gather(reward, 1, temp_a.long().unsqueeze(1))>torch.mean(reward, dim=-1, keepdim=True)).sum()/temp_s.shape[0]}\n")

def make_opt(params, args):
    params = list(params)
    if not len(params):
        return None
    if args.opt == 'adam':
        opt = torch.optim.Adam(params, args.learning_rate,
                               betas=(args.adam_beta1, args.adam_beta2))
    elif args.opt == 'msgd':
        opt = torch.optim.SGD(params, args.learning_rate, momentum=args.momentum)
    return opt

def compute_empirical_distribution_error(env, visited):
    if not len(visited):
        return 1, 100
    hist = defaultdict(int)
    for i in visited:
        hist[i] += 1
    td, end_states, true_r = env.true_density()
    true_density = tf(td)
    Z = sum([hist[i] for i in end_states])
    estimated_density = tf([hist[i] / Z for i in end_states])
    # print(estimated_density,true_density,end_states);input()
    k1 = torch.abs(estimated_density - true_density).mean().item()
    # KL divergence
    kl = (true_density * torch.log((true_density+1e-7)/(estimated_density+1e-7))).mean().item()
    return k1, kl

def main(args):
    set_seed(args.seed)
    args.dev = torch.device(args.device)
    set_device(args.dev)
    print('device', args.dev)
    f = {'default': None,
         'corners': func_corners,
    }[args.func]

    args.is_mcmc = False
    env = GridEnv(args.horizon, args.ndim, func=f, allow_backward=args.is_mcmc)
    envs = [GridEnv(args.horizon, args.ndim, func=f, allow_backward=args.is_mcmc)
            for _ in range(args.bufsize)]
    
    if args.method == 'dac_backward':
        args.use_regularization = True
    else:
        args.use_regularization = False

    agent = FlowNetAgent(args, envs)

    wandb.init(project=f"offline-hypergrid-{args.group}" if not args.record_gail else "offline-hypergrid-test", config=args, name=
               f"{args.dataType}_{args.method}_data-{args.replay_size}_seed-{args.seed}")

    agent.learn_imitation(args)
    agent.replay.gail = agent.gail

    opt = make_opt(agent.parameters(), args)

    # metrics
    all_visited = []
    last_idx = 0
    mode_dict = {k: False for k in np.ndindex(tuple([2,]*args.ndim))}

    ttsr = max(int(args.train_to_sample_ratio), 1)
    sttr = max(int(1/args.train_to_sample_ratio), 1) # sample to train ratio

    print('train begin')
    for i in tqdm(range(args.n_train_steps+1), disable=not args.progress):
        data = []
        for j in range(sttr):
            data += agent.sample_replay(args.mbsize*16)
            agent.sample_many(args.mbsize,all_visited)
        for j in range(ttsr):
            losses = agent.learn_from(data) # returns (opt loss, *metrics)
            if losses is not None:
                losses[0].backward()
                if args.clip_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(agent.parameters(),
                                                   args.clip_grad_norm)
                opt.step()
                opt.zero_grad()
        if not i % 100:
            smode_ls = [env.s2mode(s) for s in all_visited[last_idx:]]
            visited_mode_ls = [((smode+1)/2).to(torch.int32) for smode in smode_ls if smode.prod() != 0]
            for mode in visited_mode_ls:
                mode_dict[tuple(mode.cpu().numpy())] = True
            num_modes = len([None for k, v in mode_dict.items() if v is True])

            logger.log({
                "train/states_visited": len(all_visited),
                "train/loss": torch.mean(losses[0]).item(),
                "train/flow_loss": torch.mean(losses[1]).item(),
                "train/term_loss": torch.mean(losses[2]).item(),
                "train/num_modes_found": num_modes
            }, step=i)

            last_idx = len(all_visited)

        if not i % 1000:
            k1, kl = compute_empirical_distribution_error(env, all_visited[-50000:])

            logger.log({
                "eval/empirical_L1_distance": k1,
                "eval/KL_divergence": kl,
                "eval/states_visited": len(all_visited)
            }, step=i)

if __name__ == '__main__':
    args = parser.parse_args()
    torch.set_num_threads(1)
    main(args)
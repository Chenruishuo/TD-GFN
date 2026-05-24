import argparse
import copy
import gzip
import heapq
import itertools
import os
import pickle
from collections import defaultdict
from itertools import count
import torch.nn.functional as F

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
parser.add_argument("--method", default='dac_backward_tb', type=str)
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
parser.add_argument("--sigma_coef", default=7, type=float)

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
        # 将终止状态的 one-hot 观测转换为整型索引张量 (batch_size, ndim)
        states_tensor = torch.stack([torch.as_tensor(s, dtype=torch.int8, device=_dev[0]) for s in states])
        states_obs = torch.stack([self.env.obs2s(s) for s in states_tensor])
        
        # 初始化结果列表
        all_trajs = [[] for _ in range(len(states))]
        active_mask = torch.ones(len(states), dtype=torch.bool, device=_dev[0])
        early_stop_mask = torch.zeros(len(states), dtype=torch.bool, device=_dev[0])
        # 如果不是边界终止(max < horizon-1)，则上一前向步一定是停止动作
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
        data = torch.load(path)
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
    
    def backward_mask(self, s):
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
        self.P_F = make_mlp([args.horizon * args.ndim] +
                              [args.n_hid] * args.n_layers +
                              [args.ndim+1]).to(args.device)
        self.P_B = make_mlp([args.horizon * args.ndim] +
                              [args.n_hid] * args.n_layers +
                              [args.ndim]).to(args.device)
        self.device = args.device
        self.target_P_F = copy.deepcopy(self.P_F).to(args.device)
        self.target_P_B = copy.deepcopy(self.P_B).to(args.device)
        self.envs = envs
        self.ndim = args.ndim
        self.tau = args.bootstrap_tau
        self.logZ = Scalar(0.0).to(args.device)  # logZ is a scalar parameter

        if 'mixed' not in args.dataType:
            self.replay = ReplayBuffer(args, envs[0])  
            loaded_data = torch.load(args.dataType)
            # print(len(loaded_data));input()
            self.replay.load_data(loaded_data, args)
        else:
            if args.ndim == 4 and args.horizon == 8:
                self.replay = ReplayBuffer(args, envs[0])
                loaded_data1 = torch.load('expert.pt')
                loaded_data2 = torch.load('random.pt')
                self.replay.load_data(loaded_data1, args, loaded_data2, args.expert_ratio)
            else:
                self.replay = ReplayBuffer(args, envs[0])
                loaded_data1 = torch.load(f'expert_{args.horizon}^{args.ndim}.pt')
                loaded_data2 = torch.load(f'random_{args.horizon}^{args.ndim}.pt')
                self.replay.load_data(loaded_data1, args, loaded_data2, args.expert_ratio)

        self.gail = DAC(args, self.replay, envs[0])

    def parameters(self):
        return list(self.P_F.parameters()) + list(self.P_B.parameters()) + [self.logZ.constant]
        
    def sample_many(self, mbsize, all_visited):
        batch = []
        s = tf([i.reset()[0] for i in self.envs])
        done = [False] * mbsize
        while not all(done):
            # Note to self: this is ugly, ugly code
            with torch.no_grad():
                model_logits = self.P_F(s)
                mask = self.gail.forward_mask(s)[0]
                mask[:,-1] = True
                model_logits[~mask] = -tf([1000])
                try:
                    acts = Categorical(logits=model_logits).sample()
                except:
                    print('model_logits', model_logits)
                    print('mask', mask)
                    print('s', s)
                    raise ValueError("Invalid logits for sampling actions.")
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
        return self.replay.sample_trajs(spsize, training=True)

    def learn_from(self, batch):
        """
        使用 Trajectory Balance (TB) loss 来训练 GFlowNet。
        
        Args:
            batch (list): 一个包含多条轨迹(traj)的列表。
                        每条轨迹(traj)是一个列表，包含(s, a, r, sp, done)元组。
        """
        
        # 用于存储每个轨迹的TB loss
        trajectory_losses = []

        # 遍历batch中的每一条完整轨迹
        for traj in batch:
            # 1. 从轨迹中提取数据并转换为Tensor
            # states: (s_0, s_1, ..., s_{n-1})
            # actions: (a_0, a_1, ..., a_{n-1})
            # rewards: (r_0, r_1, ..., r_{n-1}) -> 我们只关心最后的 R(x)
            states, actions, rewards, states_after, _ = map(list, zip(*traj))

            states = torch.stack(states).squeeze(dim=1).to(self.device)
            states_after = torch.stack(states_after).squeeze(dim=1).to(self.device)
            actions = torch.stack(actions).long().to(self.device)
            
            # 轨迹的最终奖励 R(x) 是最后一步的 reward
            # 添加一个小的 epsilon 防止 log(0)
            log_reward = torch.log(rewards[0] + 1e-9)
            # if actions[0] != self.ndim:  # 如果动作不是停止动作
            #     print(states, actions, rewards)
            #     import pdb; pdb.set_trace()

            # 2. 计算前向概率的对数和： log P_F(τ) = Σ log P_F(a_t | s_t)
            # P_F 是前向策略网络
            fwd_logits = self.P_F(states)
            
            # 应用前向掩码来屏蔽无效动作
            # 假设 self.gail.forward_mask 返回一个布尔掩码
            fwd_mask = self.gail.forward_mask(states)[0]
            fwd_mask[:,-1] = True
            fwd_logits[~fwd_mask] = -torch.inf # 将无效动作的logits设为负无穷

            log_fwd_probs = F.log_softmax(fwd_logits, dim=1)
            
            # 提取轨迹中实际采取的动作的对数概率
            sum_log_pf = log_fwd_probs[torch.arange(len(traj)), actions.squeeze()].sum()

            # 3. 计算后向概率的对数和： log P_B(τ) = Σ log P_B(a'_t | s_{t+1})
            # P_B 是后向策略网络
            # 后向网络的状态是前向网络的目标状态(sp)
            if len(traj) > 1:  # 确保轨迹长度大于1
                if actions[0][0] == self.ndim:
                    states_after = states_after[1:]
                    actions = actions[1:]
                bwd_logits = self.P_B(states_after)
                
                # 注意：这里需要一个后向掩码，逻辑与前向掩码类似
                # 假设您有一个 self.gail.backward_mask 方法
                # 如果没有，您需要根据环境逻辑实现它
                bwd_mask = self.gail.backward_mask(states_after)[0] # 假设存在
                bwd_logits[~bwd_mask] = -torch.inf # 将无效后向动作的logits设为负无穷
                
                log_bwd_probs = F.log_softmax(bwd_logits, dim=1)
                
                # 假设从 s_{t+1} 回到 s_t 的后向动作与 a_t 具有相同的索引
                # 如果不是这种情况，您需要一个函数来映射前向动作到后向动作
                sum_log_pb = log_bwd_probs[torch.arange(actions.shape[0]), actions.squeeze()].sum()
            else:
                # 如果轨迹长度为1，则后向概率为0
                sum_log_pb = torch.tensor(0.0, device=self.device)

            # 4. 计算该轨迹的TB loss
            # loss = (logZ + ΣlogP_F - ΣlogP_B - logR)^2
            traj_loss = (self.logZ() + sum_log_pf - sum_log_pb - log_reward).pow(2)
            if traj_loss.isinf() or traj_loss.isnan():
                continue # those trajectories generated by end states not connected to the start state
            trajectory_losses.append(traj_loss)

        # 5. 计算整个batch的平均损失
        loss = torch.stack(trajectory_losses).mean()

        # TB loss不直接区分 term_loss 和 flow_loss，这里返回0或loss本身作为占位符
        # 这样可以保持与之前日志记录代码的兼容性
        with torch.no_grad():
            term_loss = torch.tensor(0.0, device=self.device)
            flow_loss = torch.tensor(0.0, device=self.device)
            # 或者您可以将 loss.item() 赋值给它们用于监控
            # term_loss = loss.detach()
            # flow_loss = loss.detach()
            
        # 目标网络更新（如果使用）
        if self.tau > 0:
            # TB loss 通常不与目标网络一起使用，但如果您的架构需要，可以保留
            # 注意：TB loss需要同时训练 P_F 和 P_B，这里的目标网络更新逻辑可能需要调整
            # 例如，为 P_F 和 P_B 分别维护目标网络
            with torch.no_grad():
                for pf_param, pf_target_param in zip(self.P_F.parameters(), self.target_P_F.parameters()):
                    pf_target_param.data.mul_(1 - self.tau).add_(self.tau * pf_param.data)
                for pb_param, pb_target_param in zip(self.P_B.parameters(), self.target_P_B.parameters()):
                    pb_target_param.data.mul_(1 - self.tau).add_(self.tau * pb_param.data)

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
                "train/logZ": agent.logZ().item(),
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



        
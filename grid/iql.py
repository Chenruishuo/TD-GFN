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


parser = argparse.ArgumentParser()
parser.add_argument("--group", default='clamped', type=str)
# parser.add_argument("--save_path", default='results', type=str)
parser.add_argument("--device", default='cpu', type=str)
parser.add_argument("--seed", default=0, type=int)
parser.add_argument("--dataType", default='null.pt', type=str)
parser.add_argument("--expert_ratio", default=0.5, type=float)
parser.add_argument("--progress", action='store_true')
parser.add_argument("--replay_size", default=1e8, type=int)

#
parser.add_argument("--method", default='iql-argmax', type=str)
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

# Flownet
parser.add_argument("--bootstrap_tau", default=0., type=float)

parser.add_argument("--clip_grad_norm", default=0., type=float)

# IQL parameters
parser.add_argument("--temperature", default=1.0, type=float, help="Temperature parameter for advantage weighting")
parser.add_argument("--expectile", default=0.9, type=float, help="Expectile parameter for value function regression")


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

class GridEnv:

    def __init__(self, horizon, ndim=2, xrange=[-1, 1], func=None, allow_backward=False):
        self.horizon = horizon
        self.start = [xrange[0]] * ndim
        self.ndim = ndim
        self.width = xrange[1] - xrange[0]
        self.func = (
            (lambda x: ((np.cos(x * 50) + 1) * norm.pdf(x * 5)).prod(-1) + 0.01)
            if func is None else func)
        self.xspace = np.linspace(*xrange, horizon)
        self.allow_backward = allow_backward  # If true then this is a
                                              # MCMC ergodic env,
                                              # otherwise a DAG
        self._true_density = None


    def obs(self, s=None):
        s = np.int32(self._state if s is None else s)
        z = np.zeros((self.horizon * self.ndim), dtype=np.float32)
        # print('s is',s, len(s))
        z[np.arange(len(s)) * self.horizon + s] = 1
        return z
    
    def obs2s(self, obs):
        return np.argmax(obs.reshape((self.ndim, self.horizon)), 1)

    def s2x(self, s):
        return (self.obs(s).reshape((self.ndim, self.horizon)) * self.xspace[None, :]).sum(1)
    
    # [1, 6, 3] -> [1, -1, 0]
    # 1 or -1 means in mode, 0 means not in mode
    def s2mode(self, s):
        ret = np.int32([0] * self.ndim)
        x = self.s2x(s)
        ret += np.int32((x > 0.6) * (x < 0.8))
        ret += -1 * np.int32((x > -0.8) * (x < -0.6))
        return ret

    def reset(self):
        self._state = np.int32([0] * self.ndim) 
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
        all_int_states = np.int32(list(itertools.product(*[list(range(self.horizon))]*self.ndim)))
        state_mask = np.array([len(self.parent_transitions(s, False)[0]) > 0 or sum(s) == 0
                               for s in all_int_states])
        all_xs = (np.float32(all_int_states) / (self.horizon-1) *
                  (self.xspace[-1] - self.xspace[0]) + self.xspace[0])
        traj_rewards = self.func(all_xs)[state_mask]
        self._true_density = (traj_rewards / traj_rewards.sum(),
                              list(map(tuple,all_int_states[state_mask])),
                              traj_rewards)
        return self._true_density

def make_mlp(l, act=nn.LeakyReLU(), tail=[]):
    """makes an MLP with no top layer activation"""
    return nn.Sequential(*(sum(
        [[nn.Linear(i, o)] + ([act] if n < len(l)-2 else [])
         for n, (i, o) in enumerate(zip(l, l[1:]))], []) + tail))

class ReplayBuffer:
    def __init__(self, env):
        self.buf = []
        self.env = env

    def load_data(self, data, args):
        self.buf = data
        if len(self.buf) > args.replay_size:
            self.buf = self.buf[-args.replay_size:]
        else:
            args.replay_size = len(self.buf)

    def sample(self, sample_size):
        if not len(self.buf): 
            return []
        idxs = np.random.randint(0, len(self.buf), sample_size)
        result = [self.buf[i] for i in idxs]
        # return self.buf[idxs]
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
        
    def sample(self, sample_size, training=None):
        if not len(self.buf): 
            return []
        idxs = np.random.randint(0, len(self.buf), sample_size)
        result = [self.buf[i] for i in idxs]
        return result

class PolicyBeta:
    def s2idx(self, s):
        s = s.reshape(self.ndim,self.horizon)
        idxs = s.argmax(-1)
        res,base = 0,1
        for i in range(len(idxs)):
            res += (idxs[i]) * base
            base *= self.horizon
            # print('idxs i',idxs[i],'res',res,'base',base)
        if isinstance(res, torch.Tensor):
            res=res.item()
        return res

    def __init__(self, args, replay, envs):
        self.replay=replay
        self.envs = envs
        self.ndim=args.ndim
        self.horizon = args.horizon
        self.mp=set()
        self.mask_type = args.mask_type
        for i in self.replay.buf:
            if self.mask_type == 'edge':
                self.mp.add((self.s2idx(i[0]),self.s2idx(i[3])))
            elif self.mask_type == 'node':
                self.mp.add(self.s2idx(i[0]))
                self.mp.add(self.s2idx(i[3]))
            else:
                raise ValueError('mask type not supported')
        print('test mp ok ',(0,1) in self.mp)
    
    def parent_transitions(self, s, used_stop_action):
        if used_stop_action:
            return [self.envs[0].obs(s)], [self.ndim]
        parents = []
        actions = []
        sidx=self.s2idx(self.envs[0].obs(s))
        for i in range(self.ndim):
            if s[i] > 0:
                sp = s + 0
                sp[i] -= 1
                spidx=self.s2idx(self.envs[0].obs(sp))
                if sp.max() == self.horizon-1: # can't have a terminal parent
                    continue
                if self.mask_type == 'edge':
                    if (spidx,sidx) not in self.mp:
                        continue
                elif self.mask_type == 'node':
                    if spidx not in self.mp or sidx not in self.mp:
                        continue
                parents += [self.envs[0].obs(sp)]
                actions += [i]
        return parents, actions
    
    def foward_mask(self, s):
        mask = []
        sidx=self.s2idx(self.envs[0].obs(s))
        for i in range(self.ndim):
            sp = s + 0
            if sp[i]<self.horizon-1:
                sp[i] += 1
                spidx=self.s2idx(self.envs[0].obs(sp))
                mask.append((sidx,spidx) in self.mp if self.mask_type == 'edge' 
                            else (sidx in self.mp and spidx in self.mp))
            else : mask.append(False)
        mask.append((sidx,sidx) in self.mp if self.mask_type == 'edge'
                    else sidx in self.mp)
        return mask
    
class Scalar(nn.Module):
    def __init__(self, init_value: float):
        super().__init__()
        self.constant = nn.Parameter(torch.tensor(init_value, dtype=torch.float32))

    def forward(self) -> nn.Parameter:
        return self.constant

class IQLAgent:
    def __init__(self, args, envs):
        # Q-网络 - 输入状态，输出每个动作的Q值
        self.q_model = make_mlp([args.horizon * args.ndim] +
                               [args.n_hid] * args.n_layers +
                               [args.ndim+1])
        self.q_model.to(args.dev)
        self.q_target = copy.deepcopy(self.q_model)
        
        # V-网络 - 输入状态，输出状态值V(s)
        self.v_model = make_mlp([args.horizon * args.ndim] +
                               [args.n_hid] * args.n_layers +
                               [1])
        self.v_model.to(args.dev)
        
        # 策略网络 - 输入状态，输出动作概率
        self.policy = make_mlp([args.horizon * args.ndim] +
                              [args.n_hid] * args.n_layers +
                              [args.ndim+1])
        self.policy.to(args.dev)
        
        self.envs = envs
        self.ndim = args.ndim
        self.tau = args.bootstrap_tau  # 用于目标网络更新
        self.temperature = args.temperature  # 用于策略学习时的温度参数
        self.expectile = args.expectile  # 期望回归的参数
        
        # 加载数据
        if args.dataType != 'mixed.pt':
            self.replay = ReplayBuffer(envs[0])  
            loaded_data = torch.load(args.dataType)
            self.replay.load_data(loaded_data, args)
        else:
            self.replay = MixedReplayBuffer(args, envs[0])
            loaded_data1 = torch.load('expert.pt')
            loaded_data2 = torch.load('random.pt')
            self.replay.load_data(loaded_data1, loaded_data2, args)

    def expectile_loss(self, diff, expectile=0.8):
        """计算期望回归损失"""
        weight = torch.where(diff > 0, expectile, (1 - expectile))
        return weight * (diff ** 2)

    def parameters(self):
        """返回所有需要优化的参数"""
        return list(self.q_model.parameters()) + list(self.v_model.parameters()) + list(self.policy.parameters())
    
    def get_optimizers(self, args):
        """为不同网络创建优化器"""
        q_optimizer = torch.optim.Adam(self.q_model.parameters(), lr=3*args.learning_rate)
        v_optimizer = torch.optim.Adam(self.v_model.parameters(), lr=3*args.learning_rate)
        policy_optimizer = torch.optim.Adam(self.policy.parameters(), lr=3*args.learning_rate)
        return q_optimizer, v_optimizer, policy_optimizer
    
    def sample_many(self, mbsize, all_visited):
        """采样轨迹"""
        batch = []
        s = tf([i.reset()[0] for i in self.envs])
        done = [False] * mbsize
        while not all(done):
            with torch.no_grad():
                logits = self.policy(s)
                # sample最大的action
                acts = torch.argmax(logits, dim=-1)
            
            step = [i.step(a) for i,a in zip([e for d, e in zip(done, self.envs) if not d], acts)]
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
                    all_visited.append(tuple(sp))
        return batch
    
    def sample_replay(self, spsize):
        """从经验回放缓冲区采样"""
        return self.replay.sample(spsize)

    def learn_from(self, batch, optimizers):
        """从批量数据中学习"""
        q_optimizer, v_optimizer, policy_optimizer = optimizers
        loginf = tf([1000])
        
        # 解析批次数据
        s, a, r, sp, done = map(lambda x: torch.cat(x).to(_dev[0]), zip(*batch))
        
        # 将动作转为长整型
        a_long = a.long()
        
        # 1. 更新V-函数
        with torch.no_grad():
            # 计算Q值
            q_values = self.q_model(s)
            q_a = q_values.gather(1, a_long.unsqueeze(-1)).squeeze(-1)  # Q(s,a)
        
        # 计算V(s)
        v_s = self.v_model(s).squeeze(-1)
        
        # 计算V函数的期望回归损失
        v_diff = q_a - v_s
        v_loss = self.expectile_loss(v_diff, self.expectile).mean()
        
        # 更新V函数
        v_optimizer.zero_grad()
        v_loss.backward()
        v_optimizer.step()
        
        # 2. 更新Q-函数
        # 计算TD目标
        with torch.no_grad():
            next_v = self.v_model(sp).squeeze(-1)
            next_v = next_v * (1 - done.squeeze(-1))
            q_target = r.squeeze(-1) + 0.99 * next_v
        
        # 当前的Q估计
        q_values = self.q_model(s)
        q_a = q_values.gather(1, a_long.unsqueeze(-1)).squeeze(-1)
        
        # 计算TD损失
        q_loss = (q_a - q_target).pow(2).mean()
        
        # 更新Q函数
        q_optimizer.zero_grad()
        q_loss.backward()
        q_optimizer.step()
        
        # 3. 更新策略
        with torch.no_grad():
            # 计算优势函数 A(s,a) = Q(s,a) - V(s)
            q_values = self.q_model(s)
            v_s = self.v_model(s).squeeze(-1)
            
            # 计算每个动作的优势
            advantages = q_values - v_s.unsqueeze(-1)
            
            # 根据优势加权计算目标策略
            exp_advantages = torch.exp(advantages / self.temperature)
            target_probs = exp_advantages / exp_advantages.sum(dim=1, keepdim=True)
        
        # 计算当前策略的对数概率
        policy_logits = self.policy(s)
        log_probs = torch.log_softmax(policy_logits, dim=1)
        
        # 使用KL散度作为策略损失，使策略向目标策略靠近
        policy_loss = -(target_probs * log_probs).sum(dim=1).mean()
        
        # 更新策略
        policy_optimizer.zero_grad()
        policy_loss.backward()
        policy_optimizer.step()
        
        # 如果使用目标网络，执行软更新
        if self.tau > 0:
            for param, target_param in zip(self.q_model.parameters(), self.q_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        
        # 计算一些指标用于日志记录
        with torch.no_grad():
            term_loss = q_loss * done.mean()
            flow_loss = q_loss * (1-done).mean()
        
        return (q_loss + v_loss + policy_loss), term_loss, flow_loss
    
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
    k1 = abs(estimated_density - true_density).mean().item()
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
    # 读取数据
    args.is_mcmc = args.method in ['mars', 'mcmc']

    env = GridEnv(args.horizon, args.ndim, func=f, allow_backward=args.is_mcmc)
    envs = [GridEnv(args.horizon, args.ndim, func=f, allow_backward=args.is_mcmc)
            for i in range(args.bufsize)]
    
    agent = IQLAgent(args, envs)
    optimizers = agent.get_optimizers(args)

    wandb.init(project=f"offline-hypergrid-{args.group}", config=args, name=
               f"{args.dataType}_{args.method}-{args.mask_type}_data-{args.replay_size}_seed-{args.seed}")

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
            agent.sample_many(args.mbsize, all_visited)
        for j in range(ttsr):
            losses = agent.learn_from(data, optimizers) # returns (opt loss, *metrics)
            if args.clip_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(agent.parameters(),
                                              args.clip_grad_norm)

        if not i % 100:
            smode_ls = [env.s2mode(s) for s in all_visited[last_idx:]]
            visited_mode_ls = [((smode+1)/2).astype(np.int32) for smode in smode_ls if smode.prod() != 0]
            for mode in visited_mode_ls:
                mode_dict[tuple(mode)] = True
            num_modes = len([None for k, v in mode_dict.items() if v is True])

            wandb.log({
                "train/states_visited": len(all_visited),
                "train/loss": np.mean(losses[0].item()),
                "train/flow_loss": np.mean(losses[1].item()),
                "train/term_loss": np.mean(losses[2].item()),
                "train/num_modes_found": num_modes
            }, step=i)

            last_idx = len(all_visited)

        if not i % 1000:
            k1, kl = compute_empirical_distribution_error(env, all_visited[-50000:])

            wandb.log({
                "eval/empirical_L1_distance": k1,
                "eval/KL_divergence": kl,
                "eval/states_visited": len(all_visited)
            }, step=i)

    wandb.log({"final_num_modes_found": num_modes})

if __name__ == '__main__':
    args = parser.parse_args()
    torch.set_num_threads(1)
    main(args) 
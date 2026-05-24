import torch
import numpy as np
import itertools
from scipy.stats import norm
from collections import defaultdict
import argparse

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

def func_corners(x):
    ax = abs(x)
    return (ax > 0.5).prod(-1) * 0.5 + ((ax < 0.8) * (ax > 0.6)).prod(-1) * 2 + 1e-3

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
tf = lambda x: to_tensor(x, dtype=torch.float32, device=torch.device("cpu"))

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

def get_info(env, data):
    visited_states = set()
    end_states = set()
    all_end_states = []
    visited_modes = set()
    visited_rewards = []
    for i in range(len(data)):
        s, a, r, sp, done = data[i]
        s_read = torch.argmax(s.reshape((4, 8)), 1)
        sp_read = torch.argmax(sp.reshape((4, 8)), 1)
        visited_states.add(tuple(s_read.tolist()))
        visited_states.add(tuple(sp_read.tolist()))
        if done:
            end_states.add(tuple(sp_read.tolist()))
            all_end_states.append(tuple(sp_read.tolist()))
            visited_rewards.append(r.item())
            mode = (env.s2mode(sp_read)+1)/2
            if mode.prod() != 0:
                visited_modes.add(tuple(mode.tolist()))
    k1, kl = compute_empirical_distribution_error(env, all_end_states)
    return {"visited_states": len(visited_states), 
            "end_states": len(end_states), 
            "visited_modes": len(visited_modes), 
            "mean_visited_rewards": sum(visited_rewards)/len(visited_rewards), 
            "reward_sum": sum(visited_rewards), "k1": k1, "kl": kl}

env = GridEnv(horizon=8, ndim=4, func=func_corners, allow_backward=False)
parser = argparse.ArgumentParser()
parser.add_argument("--replay_size", type=int, default=20000)
args = parser.parse_args()
replay_size = args.replay_size
expert_data = torch.load("expert.pt")[-replay_size:]
median_data = torch.load("median1.pt")[-replay_size:]
mixed_data = torch.load("expert.pt")[-replay_size//2:] + torch.load("random.pt")[-replay_size//2:]
random_data = torch.load("random.pt")[-replay_size:]
bad_data = torch.load("bad.pt")[-replay_size:]
expert_info = get_info(env, expert_data)
median_info = get_info(env, median_data)
mixed_info = get_info(env, mixed_data)
random_info = get_info(env, random_data)
bad_info = get_info(env, bad_data)
print("Replay size: ", replay_size)
print("Expert info: ", expert_info)
print("Median info: ", median_info)
print("Mixed info: ", mixed_info)
print("Random info: ", random_info)
print("Bad info: ", bad_info)
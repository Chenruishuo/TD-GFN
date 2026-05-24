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

parser.add_argument("--save_path", default='models', type=str)
parser.add_argument("--device", default='cpu', type=str)
parser.add_argument("--seed", default=0, type=int)
parser.add_argument("--dataType", default='null.pt', type=str)
parser.add_argument("--progress", action='store_true')

#
parser.add_argument("--method", default='bimorec_gfn', type=str)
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

# GAIL
parser.add_argument("--record_gail", default=False, type=lambda x: (str(x).lower() == 'true'))
parser.add_argument("--gail_epochs", default=5000, type=int)
parser.add_argument("--n_ensemble", default=10, type=int)
parser.add_argument("--ensemble", default=False, type=lambda x: (str(x).lower() == 'true'))
parser.add_argument("--disc_lr", default=3e-5, type=float)
parser.add_argument("--actor_lr", default=1e-5, type=float)
parser.add_argument("--alpha_multiplier", default=1, type=float)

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
    def __init__(self, env):
        self.buf = []
        self.env = env

    def load_data(self, data):
        self.buf = data

    def sample(self, sample_size):
        if not len(self.buf): 
            return []
        idxs = np.random.randint(0, len(self.buf), sample_size)
        result = [self.buf[i] for i in idxs]
        # return self.buf[idxs]
        return result

class GAIL:
    def __init__(self, args, replay, env):
        self.replay=replay
        self.device=torch.device(args.device)
        self.forward_actor=make_mlp([args.horizon * args.ndim] +
                                [args.n_hid] * args.n_layers +
                                [args.ndim+1]).to(self.device)
        self.backward_actor=make_mlp([args.horizon * args.ndim] +
                                [args.n_hid] * args.n_layers +
                                [args.ndim+1]).to(self.device)
        self.forward_discriminator=nn.Sequential(
                    make_mlp([args.horizon * args.ndim + args.ndim + 1] +
                            [args.n_hid] * args.n_layers +
                            [1]),
                    nn.Sigmoid()
                ).to(self.device)
        self.backward_discriminator=nn.Sequential(
                    make_mlp([args.horizon * args.ndim + args.ndim + 1] +
                            [args.n_hid] * args.n_layers +
                            [1]),
                    nn.Sigmoid()
                ).to(self.device)
        self.forward_actor_opt = torch.optim.Adam(self.forward_actor.parameters(), lr=args.actor_lr)
        self.backward_actor_opt = torch.optim.Adam(self.backward_actor.parameters(), lr=args.actor_lr)
        self.forward_discriminator_opt = torch.optim.Adam(self.forward_discriminator.parameters(), lr=args.disc_lr)
        self.backward_discriminator_opt = torch.optim.Adam(self.backward_discriminator.parameters(), lr=args.disc_lr)
        # self.both_discriminator_opt = torch.optim.Adam(list(self.forward_discriminator.parameters()) + list(self.backward_discriminator.parameters()), lr=args.disc_lr)
        self.env = env
        self.forward_discriminators = []
        self.backward_discriminators = []
        self.ensemble = args.ensemble
        self.empirical_reward_forward = None
        self.empirical_reward_backward = None
    
    def train(self, args):
        ensemble_step = args.gail_epochs // args.n_ensemble
        # wandb.init(project="train_GAIL", config=args)
        for i in range(args.gail_epochs+1):
            batch = self.replay.sample(args.mbsize*16)
            s, a, r, sp, done = map(lambda x: torch.cat(x).to(self.device), zip(*batch))
            a = torch.nn.functional.one_hot(a.long(), num_classes=self.env.ndim+1).to(self.device)
        
            self.forward_discriminator.train()
            self.backward_discriminator.train()

            with torch.no_grad():
                a_forward_sampled = Categorical(logits=self.forward_actor(s)).sample()
                a_backward_sampled = Categorical(logits=self.backward_actor(sp)).sample()
                a_forward_sampled = torch.nn.functional.one_hot(a_forward_sampled.long(), num_classes=self.env.ndim+1)
                a_backward_sampled = torch.nn.functional.one_hot(a_backward_sampled.long(), num_classes=self.env.ndim+1)
            
            expert_forward_sa = torch.cat([s, a], dim=-1)
            expert_backward_sa = torch.cat([sp, a], dim=-1)
            gen_forward_sa = torch.cat([s, a_forward_sampled], dim=-1)
            gen_backward_sa = torch.cat([sp, a_backward_sampled], dim=-1)

            d_expert_forward = self.forward_discriminator(expert_forward_sa)
            d_gen_forward = self.forward_discriminator(gen_forward_sa)
            d_expert_backward = self.backward_discriminator(expert_backward_sa)
            d_gen_backward = self.backward_discriminator(gen_backward_sa)

            loss_d_forward = - torch.log(d_expert_forward+1e-5).mean() - torch.log(1-d_gen_forward+1e-5).mean()
            loss_d_backward = - torch.log(d_expert_backward+1e-5).mean() - torch.log(1-d_gen_backward+1e-5).mean()
            self.forward_discriminator_opt.zero_grad()
            self.backward_discriminator_opt.zero_grad()
            loss_d_forward.backward()
            loss_d_backward.backward()
            if args.clip_grad_norm > 0:
                forward_discriminator_grad_norm = torch.nn.utils.clip_grad_norm_(self.forward_discriminator.parameters(), args.clip_grad_norm)
                backward_discriminator_grad_norm = torch.nn.utils.clip_grad_norm_(self.backward_discriminator.parameters(), args.clip_grad_norm)
            self.forward_discriminator_opt.step()
            self.backward_discriminator_opt.step()

            # loss_d_match = torch.square(self.imitation_reward(s, a, discriminator=self.forward_discriminator) - self.imitation_reward(sp, a, discriminator=self.backward_discriminator)).mean()
            # self.both_discriminator_opt.zero_grad()
            # loss_d_match.backward()
            # if args.clip_grad_norm > 0:
            #     both_discriminator_grad_norm = torch.nn.utils.clip_grad_norm_(list(self.forward_discriminator.parameters()) + list(self.backward_discriminator.parameters()), args.clip_grad_norm)
            # self.both_discriminator_opt.step()

            self.forward_discriminator.eval()
            self.backward_discriminator.eval()
            if i % ensemble_step == 0:
                self.forward_discriminators.append(copy.deepcopy(self.forward_discriminator))
                self.backward_discriminators.append(copy.deepcopy(self.backward_discriminator))

            self.forward_actor.train()
            self.backward_actor.train()
            forward_actor_logits = self.forward_actor(s)
            backward_actor_logits = self.backward_actor(sp)
            forward_actor_logits = forward_actor_logits - forward_actor_logits.max(-1, keepdim=True).values
            backward_actor_logits = backward_actor_logits - backward_actor_logits.max(-1, keepdim=True).values
            a_forward_gen = torch.softmax(forward_actor_logits, dim=-1)
            a_backward_gen = torch.softmax(backward_actor_logits, dim=-1)
            gen_forward_sa = torch.cat([s, a_forward_gen], dim=-1)
            gen_backward_sa = torch.cat([sp, a_backward_gen], dim=-1)

            for param in self.forward_discriminator.parameters():
                param.requires_grad = False
            for param in self.backward_discriminator.parameters():
                param.requires_grad = False
            
            d_gen_forward = self.forward_discriminator(gen_forward_sa)
            d_gen_backward = self.backward_discriminator(gen_backward_sa)
            loss_a_forward = -torch.log(d_gen_forward+1e-5).mean()
            loss_a_backward = -torch.log(d_gen_backward+1e-5).mean()
            self.forward_actor_opt.zero_grad()
            self.backward_actor_opt.zero_grad()
            loss_a_forward.backward()
            loss_a_backward.backward()
            if args.clip_grad_norm > 0:
                forward_actor_grad_norm = torch.nn.utils.clip_grad_norm_(self.forward_actor.parameters(), args.clip_grad_norm)
                backward_actor_grad_norm = torch.nn.utils.clip_grad_norm_(self.backward_actor.parameters(), args.clip_grad_norm)
            self.forward_actor_opt.step()
            self.backward_actor_opt.step()
            self.forward_actor.eval()
            self.backward_actor.eval()
            for param in self.forward_discriminator.parameters():
                param.requires_grad = True
            for param in self.backward_discriminator.parameters():
                param.requires_grad = True

            if args.record_gail and i % 20 == 0:
                wandb.log({
                    "gail/loss_d_forward": loss_d_forward.item(),
                    "gail/loss_d_backward": loss_d_backward.item(),
                    "gail/loss_a_forward": loss_a_forward.item(),
                    "gail/loss_a_backward": loss_a_backward.item()
                }, step=i)
                if args.clip_grad_norm > 0:
                    wandb.log({
                        "gail/forward_discriminator_grad_norm": forward_discriminator_grad_norm,
                        "gail/backward_discriminator_grad_norm": backward_discriminator_grad_norm,
                        "gail/forward_actor_grad_norm": forward_actor_grad_norm,
                        "gail/backward_actor_grad_norm": backward_actor_grad_norm
                    }, step=i)
    
    def imitation_reward(self, s, a, discriminator=None, backward=False):
        sa = torch.cat([s, a], dim=-1)
        if discriminator is not None:
            return -torch.log(1-discriminator(sa)+1e-5)
        if not backward:
            if self.ensemble:
                dis_res = torch.stack([d(sa) for d in self.forward_discriminators]).mean(0)
            else:
                dis_res = self.forward_discriminators[-1](sa)
        else:
            if self.ensemble:
                dis_res = torch.stack([d(sa) for d in self.backward_discriminators]).mean(0)
            else:
                dis_res = self.backward_discriminators[-1](sa)
        return -torch.log(1-dis_res+1e-5).detach()
    
    def actor_forward(self, s):
        return self.forward_actor(s)
    
    def actor_backward(self, sp):
        return self.backward_actor(sp)

    def save_model(self, path):
        torch.save({
            'forward_actor': self.forward_actor.state_dict(), 
            'backward_actor': self.backward_actor.state_dict(),
            'forward_discriminators': [d.state_dict() for d in self.forward_discriminators],
            'backward_discriminators': [d.state_dict() for d in self.backward_discriminators]
        }, path)

    def load_model(self, path):
        data = torch.load(path)
        self.forward_actor.load_state_dict(data['forward_actor'])
        self.backward_actor.load_state_dict(data['backward_actor'])
        self.forward_discriminators = []
        self.backward_discriminators = []
        for sd in data['forward_discriminators']:
            model = copy.deepcopy(self.forward_discriminator).to(self.device)
            model.load_state_dict(sd)
            self.forward_discriminators.append(model)
        for sd in data['backward_discriminators']:
            model = copy.deepcopy(self.backward_discriminator).to(self.device)
            model.load_state_dict(sd)
            self.backward_discriminators.append(model)

    def good_reward_forward(self, r):
        return r > self.empirical_reward_forward['gen'][0]-5*self.empirical_reward_forward['gen'][1]
    
    def good_reward_backward(self, r):
        return r > self.empirical_reward_backward['gen'][0]-5*self.empirical_reward_backward['gen'][1]
    
    def mask_actions(self, s, backward=False):
        # s.shape:(batch_size, self.env.horizon*self.env.ndim)
        s_repeat = torch.repeat_interleave(s, self.env.ndim+1, dim=0)
        a = torch.zeros((s.shape[0], self.env.ndim+1, self.env.ndim+1), device=self.device)
        a[:,...] = torch.eye(self.env.ndim+1, device=self.device)
        reward = self.imitation_reward(s_repeat, a.view(-1, self.env.ndim+1), backward=backward)
        reward = reward.view(s.shape[0], self.env.ndim+1)
        mask = self.good_reward_forward(reward) if not backward else self.good_reward_backward(reward)
        s_read = torch.argmax(s.reshape((-1, self.env.ndim, self.env.horizon)), -1)
        if not backward:
            rule_mask = s_read >= self.env.horizon-1
            rule_mask = torch.cat([rule_mask, torch.tensor([[False]]*s.shape[0], device=self.device)], dim=-1)
            mask[rule_mask] = False
            reward[rule_mask] = 0
        else:
            rule_mask = s_read <= 0
            rule_mask = torch.cat([rule_mask, torch.tensor([[True]]*s.shape[0], device=self.device)], dim=-1)
            mask[rule_mask] = False
            reward[rule_mask] = 0
        return mask, reward

    def parent_transitions(self, s, used_stop_action):
        mask = self.mask_actions(s, backward=True)[0][:,:-1]

        s_read = torch.argmax(s.reshape((-1, self.env.ndim, self.env.horizon)), -1)
        sp_read = s_read.unsqueeze(1).repeat(1, self.env.ndim, 1)
        sp_read[:,...] -= torch.eye(self.env.ndim, device=self.device, dtype=torch.long)
        sp = torch.zeros((s.shape[0]*self.env.ndim, self.env.ndim*self.env.horizon), device=self.device)
        index = (torch.arange(self.env.ndim, device=self.device)*self.env.horizon).unsqueeze(0).repeat(s.shape[0]*self.env.ndim, 1) + sp_read.view(-1, self.env.ndim)
        row_idx = torch.arange(sp.shape[0], device=self.device).unsqueeze(1).expand(-1, index.size(1))
        sp[row_idx,index] = 1

        rule_mask = torch.max(sp_read, dim=-1)[0] == self.env.horizon-1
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

        self.replay = ReplayBuffer(envs[0])
        loaded_data = torch.load(args.dataType)
        self.replay.load_data(loaded_data)

        self.gail = GAIL(args, self.replay, envs[0])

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
                mask = self.gail.mask_actions(s)[0]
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
        return self.replay.sample(spsize)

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
        mask = self.gail.mask_actions(sp)[0]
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
        save_path = args.save_path + f"/bigail_{args.dataType}_epoch-{args.gail_epochs}"
        os.makedirs(save_path, exist_ok=True)
        model_path = save_path + f'/seed-{args.seed}.pt'
        if os.path.exists(model_path):
            train_gail = False
            self.gail.load_model(model_path)
            print('model loaded')
        else:
            train_gail = True
            self.gail.train(args)
            self.gail.save_model(model_path)
        self.test_imitation(args)
        if train_gail:
            print("BIGAIL training done")
            exit()
    
    def test_imitation(self, args):
        batch = self.replay.sample(1024)
        temp_s, temp_a, _, temp_sp, _ = map(lambda x: torch.cat(x).to(_dev[0]), zip(*batch))
        temp_a = torch.nn.functional.one_hot(temp_a.long(), num_classes=args.ndim+1)
        forward_act = self.gail.actor_forward(temp_s)
        backward_act = self.gail.actor_backward(temp_sp)
        forward_act = forward_act - forward_act.max(-1, keepdim=True).values
        backward_act = backward_act - backward_act.max(-1, keepdim=True).values
        a_gen_forward = torch.nn.functional.one_hot(torch.argmax(forward_act, dim=-1), num_classes=args.ndim+1)
        a_gen_backward = torch.nn.functional.one_hot(torch.argmax(backward_act, dim=-1), num_classes=args.ndim+1)
        a_random = torch.nn.functional.one_hot(torch.randint(0, args.ndim+1, (1024,)), num_classes=args.ndim+1).to(_dev[0])
        real_reward_forward = self.gail.imitation_reward(temp_s, temp_a, backward=False)
        real_reward_backward = self.gail.imitation_reward(temp_sp, temp_a, backward=True)
        gen_reward_forward = self.gail.imitation_reward(temp_s, a_gen_forward, backward=False)
        gen_reward_backward = self.gail.imitation_reward(temp_sp, a_gen_backward, backward=True)
        random_reward_forward = self.gail.imitation_reward(temp_s, a_random, backward=False)
        random_reward_backward = self.gail.imitation_reward(temp_sp, a_random, backward=True)
        self.gail.empirical_reward_forward = \
            {'real': (real_reward_forward.mean().item(), real_reward_forward.std().item()),
            'gen': (gen_reward_forward.mean().item(), gen_reward_forward.std().item()),
            'random': (random_reward_forward.mean().item(), random_reward_forward.std().item())}
        self.gail.empirical_reward_backward = \
            {'real': (real_reward_backward.mean().item(), real_reward_backward.std().item()),
            'gen': (gen_reward_backward.mean().item(), gen_reward_backward.std().item()),
            'random': (random_reward_backward.mean().item(), random_reward_backward.std().item())}
        
        if args.record_gail:
            print('real reward forward:', real_reward_forward.mean().item(), real_reward_forward.std().item())
            print('real reward backward:', real_reward_backward.mean().item(), real_reward_backward.std().item())
            print('gen reward forward:', gen_reward_forward.mean().item(), gen_reward_forward.std().item())
            print('gen reward backward:', gen_reward_backward.mean().item(), gen_reward_backward.std().item())
            print('random reward forward:', random_reward_forward.mean().item(), random_reward_forward.std().item())
            print('random reward backward:', random_reward_backward.mean().item(), random_reward_backward.std().item())
        
            batch = self.replay.sample(1024)
            temp_s, temp_a, _, temp_sp, _ = map(lambda x: torch.cat(x).to(_dev[0]), zip(*batch))
            formask, forreward = self.gail.mask_actions(temp_s, backward=False)
            backmask, backreward = self.gail.mask_actions(temp_sp, backward=True)
            print("True actions forward-good percentage:", torch.gather(formask, 1, temp_a.long().unsqueeze(1)).sum()/temp_s.shape[0])
            print("True actions backward-good percentage:", torch.gather(backmask, 1, temp_a.long().unsqueeze(1)).sum()/temp_s.shape[0])
            print("All actions forward-good percentage:", formask.sum()/(formask.shape[0]*formask.shape[1]))
            print("All actions backward-good percentage:", backmask.sum()/(backmask.shape[0]*backmask.shape[1]))
            print("True actions forward-max percentage:", (forreward.argmax(-1)==temp_a).sum()/temp_s.shape[0])
            print("True actions backward-max percentage:", (backreward.argmax(-1)==temp_a).sum()/temp_s.shape[0])
            print("True actions forward-above-average percentage:", (torch.gather(forreward, 1, temp_a.long().unsqueeze(1))>torch.mean(forreward, dim=-1, keepdim=True)).sum()/temp_s.shape[0])
            print("True actions backward-above-average percentage:", (torch.gather(backreward, 1, temp_a.long().unsqueeze(1))>torch.mean(backreward, dim=-1, keepdim=True)).sum()/temp_s.shape[0])
        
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
    
    if args.method == 'bimorec_gfn':
        args.use_regularization = True
    else:
        args.use_regularization = False
    wandb.init(project="offline-hypergrid", config=args, name=
               f"{args.dataType}_{args.method}_seed-{args.seed}")

    agent = FlowNetAgent(args, envs)
    agent.learn_imitation(args)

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

            wandb.log({
                "train/states_visited": len(all_visited),
                "train/loss": torch.mean(losses[0]).item(),
                "train/flow_loss": torch.mean(losses[1]).item(),
                "train/term_loss": torch.mean(losses[2]).item(),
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



        
import argparse
import gzip
import pickle
import itertools
import time
import copy
import os.path as osp
import os

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical
from tqdm import tqdm
import wandb
import time

from lib.acquisition_fn import get_acq_fn
from lib.dataset import get_dataset
from lib.generator import get_generator
from lib.logging import get_logger
from lib.oracle_wrapper import get_oracle
from lib.proxy import get_proxy_model
from lib.utils.distance import is_similar, edit_dist
from lib.utils.env import get_tokenizer,Vocab
from lib.generator.gail import GAIL, DAC, BC

parser = argparse.ArgumentParser()

parser.add_argument("--method", default='cfn')
parser.add_argument("--group", default='new')
parser.add_argument("--cuda", default=0, type=int)
parser.add_argument("--load_scores_path", default='offline_dataset')
parser.add_argument("--sampled_seqs_path", default='results/')
# Multi-round
parser.add_argument("--num_rounds", default=1, type=int)
parser.add_argument("--task", default="amp", type=str)
parser.add_argument("--num_sampled_per_round", default=256*4, type=int) # 10k
parser.add_argument("--num_folds", default=5)
parser.add_argument("--vocab_size", default=21)
parser.add_argument("--max_len", default=65)
parser.add_argument("--gen_max_len", default=60+1)
parser.add_argument("--proxy_uncertainty", default="dropout")
parser.add_argument("--save_scores_path", default="offline_dataset")
parser.add_argument("--save_scores", default=True, type=lambda x: (str(x).lower() == 'true'))
parser.add_argument("--seed", default=0, type=int)
parser.add_argument("--run", default=-1, type=int)
parser.add_argument("--noise_params", action="store_true")
parser.add_argument("--enable_tensorboard", action="store_true")
parser.add_argument("--save_proxy_weights", default=True, type=lambda x: (str(x).lower() == 'true'))
parser.add_argument("--save_proxy_path", default='offline_dataset/proxy')
parser.add_argument("--use_uncertainty", action="store_true")
parser.add_argument("--filter", action="store_true")
parser.add_argument("--kappa", default=0.1, type=float)
parser.add_argument("--acq_fn", default="ucb", type=str)
parser.add_argument("--max_percentile", default=80, type=int)
parser.add_argument("--filter_threshold", default=0.1, type=float)
parser.add_argument("--filter_distance_type", default="edit", type=str)
parser.add_argument("--oracle_split", default="D2_target", type=str)
parser.add_argument("--proxy_data_split", default="D1", type=str)
parser.add_argument("--oracle_type", default="MLP", type=str)
parser.add_argument("--oracle_features", default="AlBert", type=str)
parser.add_argument("--medoid_oracle_dist", default="edit", type=str)
parser.add_argument("--medoid_oracle_norm", default=1, type=int)
parser.add_argument("--medoid_oracle_exp_constant", default=6, type=int)


# Generator
parser.add_argument("--gen_learning_rate", default=1e-3, type=float)
parser.add_argument("--gen_Z_learning_rate", default=1e-1, type=float)
parser.add_argument("--gen_clip", default=10, type=float)
parser.add_argument("--gen_num_iterations", default=20000, type=int)
parser.add_argument("--gen_episodes_per_step", default=16, type=int)
parser.add_argument("--gen_num_hidden", default=128, type=int)
parser.add_argument("--gen_reward_norm", default=1, type=float)
parser.add_argument("--gen_reward_exp", default=8, type=float)
parser.add_argument("--gen_reward_min", default=-8, type=float)
parser.add_argument("--gen_L2", default=0, type=float)
parser.add_argument("--gen_partition_init", default=50, type=float)

# Soft-QLearning/GFlownet gen
parser.add_argument("--gen_reward_exp_ramping", default=1, type=float)
parser.add_argument("--gen_balanced_loss", default=1, type=float)
parser.add_argument("--gen_output_coef", default=10, type=float)
parser.add_argument("--gen_loss_eps", default=1e-5, type=float)
parser.add_argument("--gen_random_action_prob", default=0.05, type=float)
parser.add_argument("--gen_sampling_temperature", default=1., type=float)
parser.add_argument("--gen_leaf_coef", default=25, type=float)
parser.add_argument("--gen_data_sample_per_step", default=8, type=int)
# PG gen
parser.add_argument("--gen_do_pg", default=0, type=int)
parser.add_argument("--gen_pg_entropy_coef", default=1e-2, type=float)
# learning partition Z explicitly
parser.add_argument("--gen_do_explicit_Z", default=0, type=int)
parser.add_argument("--gen_model_type", default="mlp")

# Proxy
parser.add_argument("--proxy_learning_rate", default=1e-4)
parser.add_argument("--proxy_type", default="regression")
parser.add_argument("--proxy_arch", default="mlp")
parser.add_argument("--proxy_num_layers", default=4)
parser.add_argument("--proxy_dropout", default=0.1)

parser.add_argument("--proxy_num_hid", default=64, type=int)
parser.add_argument("--proxy_L2", default=1e-4, type=float)
parser.add_argument("--proxy_num_per_minibatch", default=256, type=int)
parser.add_argument("--proxy_early_stop_tol", default=5, type=int)
parser.add_argument("--proxy_early_stop_to_best_params", default=0, type=int)
parser.add_argument("--proxy_num_iterations", default=30000, type=int)
parser.add_argument("--proxy_num_dropout_samples", default=25, type=int)

#Offline
parser.add_argument("--alpha", default=25.0, type=float)
parser.add_argument("--offline_data_path", default='offline_dataset/offline_data_new.pkl', type=str)
# parser.add_argument("--offline_data_sample_per_step", default=32, type=int)
parser.add_argument("--offline_data_sample_per_step", default=16, type=int)
parser.add_argument("--offline_metric_path", default='mask_metric.pkl', type=str)
parser.add_argument("--tune_learning_rate", default=2e-5, type=float)

# GAIL
parser.add_argument("--gail_epochs", default=15000, type=int)
parser.add_argument("--save_gail_path", default='offline_dataset/gail-pro_new')
parser.add_argument("--record_gail", action="store_true")
parser.add_argument("--num_ensemble", default=10, type=int)
parser.add_argument("--ensemble", default=True, type=lambda x: (str(x).lower() == 'true'))
parser.add_argument("--sigma_coef", default=2, type=float)
parser.add_argument("--use_per", default=False, type=lambda x: (str(x).lower() == 'true'))
parser.add_argument("--num_per_bin", default=100, type=int)
parser.add_argument("--correct_coef", default=1, type=float)

def count_parameters(model: nn.Module):
    return sum(p.numel() for p in model.parameters())

class MbStack:
    def __init__(self, f):
        self.stack = []
        self.f = f

    def push(self, x, i):
        self.stack.append((x, i))

    def pop_all(self):
        if not len(self.stack):
            return []
        with torch.no_grad():
            ys = self.f([i[0] for i in self.stack])
        idxs = [i[1] for i in self.stack]
        self.stack = []
        return zip(ys, idxs)


def filter_len(x, y, max_len):
    res = ([], [])
    for i in range(len(x)):
        if len(x[i]) <= max_len:
            res[0].append(x[i])
            res[1].append(y[i])
    return res


class OfflineDataset:
    def __init__(self, args, oracle):
        self.args = args
        self.oracle = oracle
        self.labels = []
        self.l2r = lambda x, t=0: (x) ** args.gen_reward_exp
        with open(args.offline_data_path,'rb') as f:
            self.offline_data,self.labels= pickle.load(f)
            self.offline_data = self.offline_data[:len(self.labels)]
        self.reward = np.array([self.l2r(i[0]) for i in self.labels])
        self.use_per = args.use_per
        self.num_per_bin = args.num_per_bin
        # with open(args.offline_metric_path,'rb') as f:
        #     self.mask_metric = pickle.load(f)
        print('offline data size',len(self.offline_data))
        alphabet = ['%', 'A', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'V', 'W', 'Y']
        vocab = Vocab(alphabet)
        self.mask_metric = {}
        cnt = 0
        for i in self.offline_data:
            final_str = i + '%'
            now_str = ''
            for j in final_str:
                new_str = now_str + j
                idx = vocab.stoi[j]
                if now_str not in self.mask_metric:
                    self.mask_metric[now_str]=[0 for i in range(21)]
                self.mask_metric[now_str][idx]=1
                now_str=new_str
            cnt +=1
            # if not cnt%1000:
                # print('process ',cnt,'dict len',len(self.mask_metric))
        print('gen metric done')
        
        # Setup prioritized experience replay bins if enabled
        if self.use_per:
            self.setup_per_bins()
        
    def setup_per_bins(self):
        """Set up prioritized experience replay (PER) bins based on rewards"""
        # Get min and max rewards
        reward_min = min(self.reward)
        reward_max = max(self.reward)
        
        # Create bins with evenly distributed boundaries
        self.bins = []
        bin_width = (reward_max - reward_min) / self.num_per_bin
        
        for i in range(self.num_per_bin):
            bin_min = reward_min + i * bin_width
            bin_max = bin_min + bin_width
            
            # Find indices of samples that fall into this bin
            bin_indices = np.where((self.reward >= bin_min) & (self.reward < bin_max if i < self.num_per_bin - 1 else self.reward <= bin_max))[0]
            bin_size = len(bin_indices)
            
            # Calculate mean reward for this bin (if bin is empty, use bin center)
            bin_mean_reward = np.mean(self.reward[bin_indices]) if bin_size > 0 else 0
            
            self.bins.append({
                'indices': bin_indices,
                'mean_reward': bin_mean_reward,
                'size': bin_size,
                'min': bin_min,
                'max': bin_max
            })
        
        # Calculate total for proportional sampling (add small epsilon to prevent division by zero)
        self.total_mean_reward = sum((bin['mean_reward']) for bin in self.bins if bin['size'] > 0) + 1e-10
        
        print(f"PER: Created {self.num_per_bin} bins from reward {reward_min:.4f} to {reward_max:.4f}")
        print(f"PER: Bin distribution: {[bin['size'] for bin in self.bins]}")
        
    def sample(self, n):
        if not self.use_per:
            # Regular random sampling
            indices = np.random.randint(0, len(self.offline_data), n)
            return ([self.offline_data[i] for i in indices],
                    [self.labels[i][0] for i in indices])
        else:
            # Prioritized sampling
            samples = []
            sample_rewards = []
            
            # Filter out empty bins
            non_empty_bins = [bin for bin in self.bins if bin['size'] > 0]
            if not non_empty_bins:
                raise ValueError("All bins are empty")
            
            # Calculate probabilities based on mean reward * size
            bin_probs = [bin['mean_reward'] / self.total_mean_reward for bin in non_empty_bins]
            
            for _ in range(n):
                # Select bin based on calculated probabilities
                bin_idx = np.random.choice(len(non_empty_bins), p=bin_probs)
                selected_bin = non_empty_bins[bin_idx]
                
                # Sample from the selected bin
                sample_idx = np.random.choice(selected_bin['indices'])
                
                samples.append(self.offline_data[sample_idx])
                sample_rewards.append(self.labels[sample_idx][0])
            
            return samples, sample_rewards
    
    def get_mask(self, state:str):
        if state not in self.mask_metric:
            if '%' in state:
                return [0 for i in range(21)]
            else:
                return [1 for i in range(21)]
        return self.mask_metric[state]
    
    def get_all(self):
        return [i + '%' for i in self.offline_data], [i[0] for i in self.labels]
    
class BackwardOfflineDataset:
    def __init__(self, args, oracle):
        self.args = args
        self.oracle = oracle
        self.labels = []
        self.l2r = lambda x, t=0: (x) ** args.gen_reward_exp
        with open(args.offline_data_path,'rb') as f:
            self.offline_data,self.labels= pickle.load(f)
            self.offline_data = self.offline_data[:len(self.labels)]
        # 从self.labels中抽样args.num_sampled_per_round*5个数据
        sample_labels = np.random.choice(np.array([i[0] for i in self.labels]), args.num_sampled_per_round*5)
        # 计算其top100的平均值
        sample_labels = sorted(sample_labels, reverse=True)[:100]
        # 计算其平均值
        mean_reward = np.mean(sample_labels)
        print("Sampled labels mean reward:", mean_reward)
        # print(len(self.offline_data),len(self.labels))
        # for i in range(len(self.offline_data)):
        #     print(oracle(self.offline_data[i]))
        #     print(self.labels[i])
        #     time.sleep(2)
        self.reward = np.array([self.l2r(i[0]) for i in self.labels])**args.correct_coef
        print(self.reward.mean(),self.reward.std())
        self.gail=None
        # with open(args.offline_metric_path,'rb') as f:
        #     self.mask_metric = pickle.load(f)
        print('offline data size',len(self.offline_data))
        alphabet = ['%', 'A', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'V', 'W', 'Y']
        vocab = Vocab(alphabet)
        self.mask_metric = {}
        cnt = 0
        for i in self.offline_data:
            final_str = i + '%'
            now_str = ''
            for j in final_str:
                new_str = now_str + j
                idx = vocab.stoi[j]
                if now_str not in self.mask_metric:
                    self.mask_metric[now_str]=[0 for i in range(21)]
                self.mask_metric[now_str][idx]=1
                now_str=new_str
            cnt +=1
            # if not cnt%1000:
                # print('process ',cnt,'dict len',len(self.mask_metric))
        print('gen metric done')
        self.selected_indices = []

    def sample(self, n):
        indices = np.random.choice(range(len(self.offline_data)), n, p=self.reward/self.reward.sum())
        return ([self.offline_data[i] for i in indices],
                [self.labels[i][0] for i in indices])
    
    def get_mask(self, state:str):
        if state not in self.mask_metric:
            if '%' in state:
                return [0 for i in range(21)]
            else:
                return [1 for i in range(21)]
        return self.mask_metric[state]
    
    def get_all(self):
        return [i + '%' for i in self.offline_data], [i[0] for i in self.labels]
    

class RolloutWorker:
    def __init__(self, args, oracle, tokenizer, offline_dataset):
        self.max_len = args.max_len
        self.max_len = args.gen_max_len - 2
        self.episodes_per_step = args.gen_episodes_per_step
        self.random_action_prob = args.gen_random_action_prob
        self.reward_exp = args.gen_reward_exp
        self.sampling_temperature = args.gen_sampling_temperature
        self.eos_tok = -1
        self.out_coef = args.gen_output_coef

        self.eos_char = tokenizer.eos_token
        self.pad_tok = 22
        self.balanced_loss = args.gen_balanced_loss == 1
        self.reward_norm = args.gen_reward_norm
        self.reward_min = torch.tensor(float(args.gen_reward_min))
        self.loss_eps = torch.tensor(float(args.gen_loss_eps)).to(args.device)
        self.leaf_coef = args.gen_leaf_coef
        self.exp_ramping_factor = args.gen_reward_exp_ramping
        
        self.tokenizer = tokenizer
        if self.exp_ramping_factor > 0:
            self.l2r = lambda x, t=0: (x) ** (1 + (self.reward_exp - 1) * (1 - 1/(1 + t / self.exp_ramping_factor)))
        else:
            self.l2r = lambda x, t=0: (x) ** self.reward_exp
        self.device = args.device
        self.args = args
        self.workers = MbStack(oracle)
        self.offline_sample = []
        self.offline_scores = []
        self.offline_dataset = offline_dataset

    def rollout(self, model, episodes, use_rand_policy=True):
        visited = []
        lists = lambda n: [list() for i in range(n)]
        states = [''] * episodes
        traj_states = [[''] for i in range(episodes)]
        traj_actions = lists(episodes)
        traj_rewards = lists(episodes)
        traj_dones = lists(episodes)

        for t in (range(self.max_len) if episodes > 0 else []):
            active_indices = np.int32([i for i in range(episodes)
                                       if not states[i].endswith(self.eos_char)])
            x = self.tokenizer.process([states[i] for i in active_indices]).to(self.device)
            lens = torch.tensor([len(i) for i in states
                                if not i.endswith(self.eos_char)]).long().to(self.device)
            with torch.no_grad():
                logits = model(x, lens, coef=self.out_coef, pad=self.pad_tok)
                if 'imitation' in self.args.method:
                    pass
                elif 'masked' in self.args.method:
                    cur_masks = torch.tensor([self.offline_dataset.get_mask(states[i]) for i in active_indices], dtype=torch.bool).to(self.device)
                    logits = logits.masked_fill(~cur_masks, -1000)
                elif 'conservative_morec' in self.args.method or 'conservative_dac' in self.args.method:
                    dataset_masks = torch.tensor([self.offline_dataset.get_mask(states[i]) for i in active_indices], dtype=torch.bool).to(self.device)
                    morec_masks = model.gail.get_mask(x, preprocess=True, ensemble=self.args.ensemble)
                    for i in range(dataset_masks.shape[0]):
                        if not torch.all(dataset_masks[i]):
                            morec_masks[i] = morec_masks[i] | dataset_masks[i]
                    logits = logits.masked_fill(~morec_masks, -1000)
                elif 'morec' in self.args.method or 'dac' in self.args.method:
                    cur_masks = model.gail.get_mask(x, preprocess=True, ensemble=self.args.ensemble)
                    logits = logits.masked_fill(~cur_masks, -1000)
            if t == 0:
                logits[:, 0] = -1000 # Prevent model from stopping
                                     # without having output anything
            try:
                cat = Categorical(logits=logits / self.sampling_temperature)
            except:
                print(states)
                print(x)
                print(logits)
                print(list(model.model.parameters()))
                import pdb; pdb.set_trace()
            actions = cat.sample()
            if use_rand_policy and self.random_action_prob > 0:
                for i in range(actions.shape[0]):
                    if np.random.uniform(0,1) < self.random_action_prob:
                        actions[i] = torch.tensor(np.random.randint(t == 0, logits.shape[1])).to(self.device)
            chars = [self.tokenizer.vocab.itos[i.item()] for i in actions]
            
            # Append predicted characters for active trajectories
            for i, c, a in zip(active_indices, chars, actions):
                if c == self.eos_char or t == self.max_len - 1:
                    self.workers.push(states[i] + (c if c != self.eos_char else ''), i)
                    r = 0
                    d = 1
                else:
                    r = 0
                    d = 0
                traj_states[i].append(states[i] + c)
                traj_actions[i].append(a)
                traj_rewards[i].append(r)
                traj_dones[i].append(d)
                states[i] += c
            if all(i.endswith(self.eos_char) for i in states):
                break
        return visited, states, traj_states, traj_actions, traj_rewards, traj_dones

    def execute_train_episode_batch(self, model, it=0, use_rand_policy=True, offline_dataset=None, only_sa=False):
        # run an episode
        lists = lambda n: [list() for i in range(n)]
        visited, states, traj_states, \
            traj_actions, traj_rewards, traj_dones = self.rollout(model, self.episodes_per_step if offline_dataset is None else 0, use_rand_policy=use_rand_policy) 
        lens = np.mean([len(i) for i in traj_rewards])
        bulk_trajs = []
        rq = []
        masks = [] #todo;特殊情况%
        if not only_sa:
            for (r, mbidx) in self.workers.pop_all():
                traj_rewards[mbidx][-1] = self.l2r(r, it)
                rq.append(r.item())
                s = states[mbidx]
                s = s + (self.eos_char if not s.endswith(self.eos_char) else '')
                visited.append((s, traj_rewards[mbidx][-1].item(), r.item()))
                bulk_trajs.append((s, traj_rewards[mbidx][-1].item()))
        if args.offline_data_sample_per_step > 0 and offline_dataset is not None:
            n = args.offline_data_sample_per_step if not only_sa else args.offline_data_sample_per_step * 10
            m = len(traj_states)
            if self.args.proxy_type == "regression":
                x, y = offline_dataset.sample(n)
            n = len(x)
            traj_states += lists(n)
            traj_actions += lists(n)
            traj_rewards += lists(n)
            traj_dones += lists(n)
            bulk_trajs += list(zip([i+self.eos_char for i in x],
                                   [self.l2r(torch.tensor(i), it) for i in y]))
            masks += lists(n)
            for i in range(len(x)):
                traj_states[i+m].append('')
                masks[i+m].append(offline_dataset.get_mask(''))
                # for c, a in zip(x[i] + self.eos_char, self.tokenizer.process([x[i] + self.eos_char])[0]-2):
                for c, a in zip(x[i] + self.eos_char, self.tokenizer.process([x[i] + self.eos_char])[0]):
                    masks[i+m].append(offline_dataset.get_mask(traj_states[i+m][-1] + c))
                    # print(traj_states[i+m][-1] + c)
                    # assert masks[i+m][-1][a]==True
                    traj_states[i+m].append(traj_states[i+m][-1] + c)
                    traj_actions[i+m].append(a)
                    traj_rewards[i+m].append(0 if c != self.eos_char else self.l2r(y[i], it))
                    traj_dones[i+m].append(float(c == self.eos_char))

        return {
            "visited": visited,
            "trajectories": {
                "traj_states": traj_states,
                "traj_actions": traj_actions,
                "traj_rewards": traj_rewards,
                "traj_dones": traj_dones,
                "states": states,
                "bulk_trajs": bulk_trajs,
                "masks": masks
            }
        }
    
    def execute_train_episode_batch_online(self, model, it=0, dataset=None, use_rand_policy=True):
        # run an episode
        lists = lambda n: [list() for i in range(n)]
        visited, states, traj_states, \
            traj_actions, traj_rewards, traj_dones = self.rollout(model, self.episodes_per_step, use_rand_policy=use_rand_policy) 
        lens = np.mean([len(i) for i in traj_rewards])
        bulk_trajs = []
        rq = []
        for (r, mbidx) in self.workers.pop_all():
            traj_rewards[mbidx][-1] = self.l2r(r, it)
            rq.append(r.item())
            s = states[mbidx]
            s = s + (self.eos_char if not s.endswith(self.eos_char) else '')
            visited.append((s, traj_rewards[mbidx][-1].item(), r.item()))
            bulk_trajs.append((s, traj_rewards[mbidx][-1].item()))
        if args.gen_data_sample_per_step > 0 and dataset is not None:
            n = args.gen_data_sample_per_step
            m = len(traj_states)
            if self.args.proxy_type == "classification":
                x, y = dataset.sample(n, 0.5)
            elif self.args.proxy_type == "regression":
                x, y = dataset.sample(n)
            x, y = filter_len(x, y, self.max_len)
            n = len(x)
            traj_states += lists(n)
            traj_actions += lists(n)
            traj_rewards += lists(n)
            traj_dones += lists(n)
            bulk_trajs += list(zip([i+self.eos_char for i in x],
                                   [self.l2r(torch.tensor(i), it) for i in y]))
            for i in range(len(x)):
                traj_states[i+m].append('')
                # for c, a in zip(x[i] + self.eos_char, self.tokenizer.process([x[i] + self.eos_char])[0]-2):
                for c, a in zip(x[i] + self.eos_char, self.tokenizer.process([x[i] + self.eos_char])[0]):
                    traj_states[i+m].append(traj_states[i+m][-1] + c)
                    traj_actions[i+m].append(a)
                    traj_rewards[i+m].append(0 if c != self.eos_char else self.l2r(y[i], 0))
                    traj_dones[i+m].append(float(c == self.eos_char))
        return {
            "visited": visited,
            "trajectories": {
                "traj_states": traj_states,
                "traj_actions": traj_actions,
                "traj_rewards": traj_rewards,
                "traj_dones": traj_dones,
                "states": states,
                "bulk_trajs": bulk_trajs
            }
        }

def sample_batch(args, rollout_worker, generator, current_dataset, oracle, sample_size):
    samples = ([], [])
    scores = []
    while len(samples[0]) <(sample_size * 5):
        rollout_artifacts = rollout_worker.execute_train_episode_batch(generator, it=0, use_rand_policy = False)
        states = rollout_artifacts["trajectories"]["states"]
        if args.filter:
            if args.proxy_type == "classification":
                states = filter_samples(args, states, current_dataset.pos_train)
                states = filter_samples(args, states, current_dataset.pos_valid)
            else:
                states = filter_samples(args, states, current_dataset.train)
                states = filter_samples(args, states, current_dataset.valid)
            states = filter_samples(args, states, samples[0])
        samples[0].extend(states)
        scores.extend([rews[-1].cpu().item() if isinstance(rews[-1],torch.Tensor) else rews[-1] for rews in rollout_artifacts["trajectories"]["traj_rewards"]])
    idx_pick = np.argsort(scores)[::-1][:sample_size]
    picked_states = np.array(samples[0])[idx_pick].tolist()
    return (picked_states, np.array(oracle(picked_states)).tolist())


def filter_samples(args, samples, reference_set):
    filtered_samples = []
    for sample in samples:
        similar = False
        for example in reference_set:
            if is_similar(sample, example, args.filter_distance_type, args.filter_threshold):
                similar = True
                break
        if not similar:
            filtered_samples.append(sample)
    return filtered_samples


def construct_proxy(args, tokenizer, dataset=None):
    proxy = get_proxy_model(args, tokenizer)
    sigmoid = nn.Sigmoid()
    if args.proxy_type == "classification":
        l2r = lambda x: sigmoid(x.clamp(min=args.gen_reward_min)) / args.gen_reward_norm
    elif args.proxy_type == "regression":
        l2r = lambda x: x.clamp(min=args.gen_reward_min) / args.gen_reward_norm
    args.reward_exp_min = max(l2r(torch.tensor(args.gen_reward_min)), 1e-32)
    acq_fn = get_acq_fn(args)
    return acq_fn(args, proxy, l2r, dataset)


def mean_pairwise_distances(seqs):
    dists = []
    for pair in itertools.combinations(seqs, 2):
        dists.append(edit_dist(*pair))
    return np.mean(dists)

def mean_novelty(seqs, seqs0):
    novs = []
    for s in seqs:
        novs.append(min([edit_dist(s, s0) for s0 in seqs0]))
    return np.mean(novs)


def log_overall_metrics(dataset, offline_dataset, i, mark, top_k = [100, 1000]):
    if offline_dataset is not None:
        ref_data, _ = offline_dataset.get_all()
    else:
        ref_data = dataset.train
    for k in top_k:
        topk = dataset.top_k(k)
        reward = np.mean(topk[1])
        dist = mean_pairwise_distances(topk[0])
        wandb.log({f"{mark}/reward{k}_all": reward,
                    f"{mark}/dist{k}_all": dist}, step=i)
        
        topk_collected = dataset.top_k_collected(k)
        reward_collected = np.mean(topk_collected[1])
        dist_collected = mean_pairwise_distances(topk_collected[0])
        nov_collected = mean_novelty(topk_collected[0], ref_data)
        wandb.log({f"{mark}/reward{k}_collected": reward_collected,
                    f"{mark}/dist{k}_collected": dist_collected,
                    f"{mark}/nov{k}_collected": nov_collected}, step=i)

def sample_offline(rollout_worker, generator, sample_size, it):
    print("Generating new offline samples")
    samples = []
    while len(samples) < sample_size:
        rollout_artifacts = rollout_worker.execute_train_episode_batch_online(generator, it=0, use_rand_policy = False)
        states = rollout_artifacts["trajectories"]["states"]
        samples.extend(states)
        print('now len is',len(samples))
        # if not len(samples) % 4000:
        #     with open(f'offline_data/{it}-steps_{len(samples)}-data.pkl','wb') as f:
        #         pickle.dump(samples,f)
    with open(f'offline_dataset/online_data/{it}-steps_{len(samples)}-data.pkl','wb') as f:
        pickle.dump(samples,f)
    print('save offline done.')

def train(args, oracle, dataset, offline_dataset):
    tokenizer = get_tokenizer(args)
    rollout_worker = RolloutWorker(args, oracle, tokenizer, offline_dataset)

    # if args.method != "online-origin":
    #     proxy = construct_proxy(args, tokenizer, dataset=dataset) # In acq setting dataset para is not used
    #     save_proxy_path = osp.join(args.save_proxy_path, f"proxy_weights_{args.proxy_uncertainty}_{args.seed}.pth")
    # else:
    online_dataset = get_dataset(args, oracle, offline=False)
    proxy = construct_proxy(args, tokenizer, dataset=online_dataset)
    print(f"Proxy model has {count_parameters(proxy.model.model):,} parameters")
    save_proxy_path = osp.join(args.save_proxy_path+"-origin", f"proxy_weights_{args.seed}.pth")
    if not osp.exists(save_proxy_path):
        os.makedirs(osp.dirname(save_proxy_path), exist_ok=True)
        args.save_proxy_path = save_proxy_path
        wandb.init(project=f"offline-bioseq-{args.group}", name=f"{args.task}-proxy_{args.method}_{args.seed}", config=args, reinit=True)
        print("Proxy Training Round 0")
        # if args.method == "online-origin":
        proxy.update(online_dataset)
        # else:
        #     proxy.update(dataset)
        wandb.finish()
    else:
        proxy.model.model.load_state_dict(torch.load(save_proxy_path))
        print("Proxy Loaded")

    if 'morec' in args.method or 'dac' in args.method:
        args.ensemble_steps = args.gail_epochs // args.num_ensemble
        gail = GAIL(args, tokenizer) if 'morec' in args.method else DAC(args, tokenizer)
        print(f"GAIL/DAC model has {count_parameters(gail):,} parameters")
        generator = get_generator(args, tokenizer, gail)
        if 'dac' in args.method:
            args.save_gail_path = args.save_gail_path.replace("gail", "dac")
        if 'backward' in args.method:
            args.save_gail_path += f"-{args.correct_coef}"
        elif args.use_per:
            args.save_gail_path += "-per"
        save_gail_path = osp.join(args.save_gail_path, f"gail_weights_{args.seed}_{args.gail_epochs}-steps.pth" if 'final' not in args.method else f"gail_weights_1_{args.gail_epochs}-steps.pth")
        if not osp.exists(save_gail_path):
            os.makedirs(osp.dirname(save_gail_path), exist_ok=True)
            if 'morec' in args.method:
                wandb.init(project="offline-bioseq-gail", name=f"{args.task}-gail_{args.seed}", config=args, reinit=True)
            else:
                wandb.init(project="offline-bioseq-dac", name=f"{args.task}-dac_{args.seed}", config=args, reinit=True)
            print("GAIL Training")
            for it in tqdm(range(args.gail_epochs)):
                rollout_artifacts = rollout_worker.execute_train_episode_batch(generator, it, offline_dataset=offline_dataset)
                train_info = gail.train_step(rollout_artifacts["trajectories"])
                if (it+1) % 10 == 0:
                    for key, val in train_info.items():
                        wandb.log({f"gail/{key}": val}, step=it+1)
                if (it+1) % args.ensemble_steps ==0:
                    gail.save_discriminator()
                    gail.save_model(save_gail_path)
                    print(f"Testing GAIL at iteration {it+1}:")
                    rollout_artifacts = rollout_worker.execute_train_episode_batch(generator, args.gail_epochs, offline_dataset=offline_dataset, only_sa=True)
                    print("One Test:")
                    gail.test_imitation(rollout_artifacts["trajectories"], ensemble=False)
                    print("Ensemble Test:")
                    gail.test_imitation(rollout_artifacts["trajectories"], ensemble=True)
            wandb.finish()
        else:
            gail.load_model(save_gail_path)
            print("GAIL Loaded")
            rollout_artifacts = rollout_worker.execute_train_episode_batch(generator, args.gail_epochs, offline_dataset=offline_dataset, only_sa=True)
            gail.test_imitation(rollout_artifacts["trajectories"], ensemble=args.ensemble)
        if args.record_gail:
            exit()
    elif 'bc' in args.method:
        args.ensemble_steps = args.gail_epochs // args.num_ensemble
        gail = BC(args, tokenizer)
        generator = gail
        args.correct_coef = 0.0
        args.use_per=False
        args.save_gail_path = args.save_gail_path.replace("gail", "bc")
        save_gail_path = osp.join(args.save_gail_path, f"bc_weights_{args.seed}_{args.gail_epochs}-steps.pth" if 'final' not in args.method else f"gail_weights_1_{args.gail_epochs}-steps.pth")
        if not osp.exists(save_gail_path):
            os.makedirs(osp.dirname(save_gail_path), exist_ok=True)
            wandb.init(project="offline-bioseq-bc", name=f"{args.task}-bc_{args.seed}", config=args, reinit=True)
            print("BC Training")
            for it in tqdm(range(args.gail_epochs)):
                rollout_artifacts = rollout_worker.execute_train_episode_batch(generator, it, offline_dataset=offline_dataset)
                train_info = gail.train_step(rollout_artifacts["trajectories"])
                if (it+1) % 10 == 0:
                    for key, val in train_info.items():
                        wandb.log({f"gail/{key}": val}, step=it+1)
                if (it+1) % args.ensemble_steps ==0:
                    gail.save_model(save_gail_path)
                    print(f"Testing BC at iteration {it+1}:")
                    rollout_artifacts = rollout_worker.execute_train_episode_batch(generator, args.gail_epochs, offline_dataset=offline_dataset, only_sa=True)
                    gail.test_imitation(rollout_artifacts["trajectories"])
            wandb.finish()
        else:
            gail.load_model(save_gail_path)
            print("BC Loaded")
            rollout_artifacts = rollout_worker.execute_train_episode_batch(generator, args.gail_epochs, offline_dataset=offline_dataset, only_sa=True)
            gail.test_imitation(rollout_artifacts["trajectories"], ensemble=args.ensemble)
        if args.record_gail:
            exit()

    if 'morec' in args.method or 'dac' in args.method:
        wandb.init(project=f"offline-bioseq-{args.group}", name=f"{args.task}_{args.method}-{args.sigma_coef}_{args.seed}", config=args, reinit=True)
    else:
        wandb.init(project=f"offline-bioseq-{args.group}", name=f"{args.task}_{args.method}_{args.seed}", config=args, reinit=True)
    print("Training")
    if 'online' in args.method:
        offline_dataset = None
        rollout_worker = RolloutWorker(args, proxy, tokenizer, offline_dataset)
        os.makedirs('offline_dataset/online_data', exist_ok=True)
    all_states_visited = []
    sampled_seqs = []
    save_path = osp.join(args.sampled_seqs_path, f"{args.method}", f"sampled_seqs_{args.seed}.pkl")
    if not osp.exists(save_path):
        os.makedirs(osp.dirname(save_path), exist_ok=True)
    for round in range(args.num_rounds):
        print(f"Round {round+1}")
        if 'imitation' in args.method:
            generator = gail
            num_iterations = args.gen_num_iterations
            args.gen_num_iterations = 0
            for it in tqdm(range(num_iterations)):
                rollout_artifacts = rollout_worker.execute_train_episode_batch(generator, it, offline_dataset=offline_dataset)
                if (it+1) % 2000 == 0 and it+1 != args.gen_num_iterations:
                    temp_dataset = copy.deepcopy(dataset)
                    batch = sample_batch(args, rollout_worker, generator, temp_dataset, oracle, args.num_sampled_per_round)
                    temp_dataset.add(batch)
                    sampled_seqs += list(zip(*batch))
                    with open(save_path, 'wb') as f:
                        pickle.dump(sampled_seqs, f)
                    log_overall_metrics(temp_dataset, offline_dataset, (it+1)+(round*args.gen_num_iterations), "eval")
        else:
            generator = get_generator(args, tokenizer) if ('morec' not in args.method and 'dac' not in args.method) else get_generator(args, tokenizer, gail)
        for it in tqdm(range(args.gen_num_iterations)):
            if 'online' not in args.method:
                rollout_artifacts = rollout_worker.execute_train_episode_batch(generator, it, offline_dataset=offline_dataset)
            else:
                rollout_artifacts = rollout_worker.execute_train_episode_batch_online(generator, it, dataset)
                
            loss, loss_info, states_visited = generator.train_step(rollout_artifacts["trajectories"])
            all_states_visited.append(states_visited)
            if (it+1) % 100 == 0:
                wandb.log({"offline_train/states_visited_cum": sum(all_states_visited)}, step=(it+1)+(round*args.gen_num_iterations))
                wandb.log({"offline_train/loss": loss.item()}, step=(it+1)+(round*args.gen_num_iterations))
                for key, val in loss_info.items():
                    wandb.log({f"offline_train/{key}": val.item()}, step=(it+1)+(round*args.gen_num_iterations))
            if (it+1) % 2000 == 0 and it+1 != args.gen_num_iterations:
                temp_dataset = copy.deepcopy(dataset)
                batch = sample_batch(args, rollout_worker, generator, temp_dataset, oracle, args.num_sampled_per_round)
                temp_dataset.add(batch)
                sampled_seqs += list(zip(*batch))
                with open(save_path, 'wb') as f:
                    pickle.dump(sampled_seqs, f)
                log_overall_metrics(temp_dataset, offline_dataset, (it+1)+(round*args.gen_num_iterations), "eval")
            # if (it+1) % 10000 == 0 and 'online' in args.method:
            #     sample_offline(rollout_worker, generator, 20000, it+1)
        batch = sample_batch(args, rollout_worker, generator, dataset, oracle, args.num_sampled_per_round)
        dataset.add(batch)
        sampled_seqs += list(zip(*batch))
        with open(save_path, 'wb') as f:
            pickle.dump(sampled_seqs, f)
        log_overall_metrics(dataset, offline_dataset, (round+1)*args.gen_num_iterations, "eval")
        if round < args.num_rounds - 1:
            print(f"Proxy Training Round {round+1}")
            proxy.update(dataset)
    wandb.finish()


def main(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.device = torch.device(f'cuda:{args.cuda}' if args.cuda>=0 else 'cpu')
    oracle = get_oracle(args)

    # new_data = (d1, oracle(d1))
    # with open('offline_dataset/offline_data_new.pkl', 'wb') as f:
    #     pickle.dump(new_data, f)
    # with open('offline_dataset/offline_data_new.txt', 'w') as f:
    #     for item in new_data:
    #         f.write("%s\n" % item)
    # exit()
    offline_dataset = OfflineDataset(args,oracle) if 'backward' not in args.method else BackwardOfflineDataset(args,oracle)
    dataset = get_dataset(args, oracle)
    train(args, oracle, dataset, offline_dataset)

if __name__ == "__main__":
    args = parser.parse_args()
    sampled_seqs = []
    main(args)
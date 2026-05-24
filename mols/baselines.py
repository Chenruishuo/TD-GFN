import argparse
import wandb
import networkx as nx
from copy import copy, deepcopy
from collections import defaultdict
from datetime import timedelta
import gc
import gzip
import os
import os.path as osp
import pickle
import psutil
import pdb
import subprocess
import sys
import threading
import time
import traceback
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import QED
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data, Batch
import torch_geometric.nn as gnn
import torch_geometric
import random

from mol_mdp_ext import MolMDPExtended, BlockMoleculeDataExtended
import model_atom, model_block, model_fingerprint
# from metrics import Evaluator
from metrics import eval_mols
import torch_scatter
import math
from einops import rearrange, reduce, repeat
from DAC import DAC
from rdkit.Chem.Scaffolds import MurckoScaffold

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
        torch.use_deterministic_algorithms(True, warn_only=True)
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

tmp_dir = "/tmp/molexp"
os.makedirs(tmp_dir, exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument("--cuda", default=0, type=int)
parser.add_argument("--group", default='', type=str)

parser.add_argument("--learning_rate", default=1e-4, help="Learning rate", type=float)
parser.add_argument("--mbsize", default=128, help="Minibatch size", type=int)
parser.add_argument("--opt_beta", default=0.9, type=float)
parser.add_argument("--opt_beta2", default=0.999, type=float)
parser.add_argument("--opt_epsilon", default=1e-8, type=float)
parser.add_argument("--nemb", default=256, help="#hidden", type=int)
parser.add_argument("--min_blocks", default=2, type=int)
parser.add_argument("--max_blocks", default=8, type=int)
parser.add_argument("--num_iterations", default=3000, type=int)
parser.add_argument("--print_interval", default=200, type=int)
parser.add_argument("--num_conv_steps", default=10, type=int)
parser.add_argument("--log_reg_c", default=2.5e-5, type=float)
parser.add_argument("--reward_exp", default=10, type=float)
parser.add_argument("--reward_norm", default=8, type=float)
parser.add_argument("--sample_prob", default=1, type=float)
parser.add_argument("--R_min", default=0.1, type=float)
parser.add_argument("--leaf_coef", default=10, type=float)
parser.add_argument("--clip_grad", default=0, type=float)
parser.add_argument("--clip_loss", default=0, type=float)
parser.add_argument("--replay_mode", default='online', type=str)
parser.add_argument("--bootstrap_tau", default=0, type=float)
parser.add_argument("--weight_decay", default=0, type=float)
parser.add_argument("--random_action_prob", default=0.05, type=float)
parser.add_argument("--array", default='', type=str)
parser.add_argument("--repr_type", default='block_graph')
parser.add_argument("--model_version", default='v4')
parser.add_argument("--run", default=0, help="run", type=int)
parser.add_argument("--save_path", default='results/')
parser.add_argument("--proxy_path", default='./data/pretrained_proxy')
parser.add_argument("--weak_proxy_path", default='./data/weak_proxy')
parser.add_argument("--print_array_length", default=False, action='store_true')
parser.add_argument("--progress", default='yes')
parser.add_argument("--floatX", default='float64')
parser.add_argument("--include_nblocks", default=False)
parser.add_argument("--balanced_loss", default=False)
parser.add_argument("--do_wrong_thing", default=False)
parser.add_argument("--data_size", default=10000, type=int)
parser.add_argument("--debug", default=False, action='store_true')
parser.add_argument("--alpha_1", default=0.01, type=float)
parser.add_argument("--alpha_multiplier", default=10.0, type=float)
parser.add_argument("--use_automatic_entropy_tuning", default=1, type=float)
parser.add_argument("--tune_learning_rate", default=2e-5, type=float)
parser.add_argument("--seed", default=1, type=int)

parser.add_argument("--obj", default='cql', type=str)
parser.add_argument("--N", default=16, type=int)
parser.add_argument("--quantile_dim", default=256, type=int)
parser.add_argument("--nvec", default=256, type=int)
parser.add_argument("--ts", default=False, action='store_true')
parser.add_argument("--quick_run", default=False, action='store_true')
parser.add_argument("--load_data", default=False, action='store_true')
parser.add_argument("--mask_path",  default='mask_data/forward_mask', type=str)
parser.add_argument("--size",  default=200000, type=int)
parser.add_argument("--entropy_coeff", default=1.0, type=float)
parser.add_argument("--cql_temp", default=1.0, type=float, help="CQL中logsumexp的温度系数")
parser.add_argument("--num_random_actions", default=20, type=int, help="CQL中用于计算random action Q值的动作数量")
parser.add_argument("--cql_min_weight", default=1.0, type=float, help="CQL中正则化项的最小权重")
parser.add_argument("--gamma", default=0.99, type=float, help="CQL中折扣因子")
parser.add_argument("--expectile_tau", default=0.9, type=float, help="IQL中expectile水平")
parser.add_argument("--advantage_temp", default=3.0, type=float, help="IQL中优势函数温度系数")

class Scalar(nn.Module):
    def __init__(self, init_value: float):
        super().__init__()
        self.constant = nn.Parameter(torch.tensor(init_value, dtype=torch.float32))

    def forward(self) -> nn.Parameter:
        return self.constant

class Dataset:

    def __init__(self, args, bpath, device, floatX=torch.double):
        self.test_split_rng = np.random.RandomState(142857)
        self.train_rng = np.random.RandomState(142857)
        self.train_mols = []
        self.test_mols = []
        self.train_mols_map = {}
        self.mdp = MolMDPExtended(bpath)
        self.mdp.post_init(device, args.repr_type, include_nblocks=args.include_nblocks)
        self.mdp.build_translation_table()
        self._device = device
        self.seen_molecules = set()
        self.stop_event = threading.Event()
        self.target_norm = [-8.6, 1.10]
        self.action_num_per_stem = 105
        self.sampling_model = None
        self.sampling_model_prob = 0
        self.floatX = floatX
        self.mdp.floatX = self.floatX
        #######
        # This is the "result", here a list of (reward, BlockMolDataExt, info...) tuples
        self.sampled_mols = []

        get = lambda x, d: getattr(args, x) if hasattr(args, x) else d
        self.min_blocks = get('min_blocks', 2)
        self.max_blocks = get('max_blocks', 10)
        self.mdp._cue_max_blocks = self.max_blocks
        self.replay_mode = get('replay_mode', 'dataset')
        self.reward_exp = get('reward_exp', 1)
        self.reward_norm = get('reward_norm', 1)
        self.random_action_prob = get('random_action_prob', 0)
        self.R_min = get('R_min', 1e-8)
        self.do_wrong_thing = get('do_wrong_thing', False)
        self.data_size=args.data_size
        self.alpha_multiplier =args.alpha_multiplier
        self.use_automatic_entropy_tuning= args.use_automatic_entropy_tuning
        self.quick_run=args.quick_run
        self.args=args

        if self.use_automatic_entropy_tuning>0:
            self.log_alpha = Scalar(0.0)
            self.alpha_optimizer = torch.optim.Adam(
                self.log_alpha.parameters(),
                lr=args.tune_learning_rate,
            )
            print('tune lr:',args.tune_learning_rate)
        else:
            self.log_alpha = Scalar(0.0)
        

        self.online_mols = []
        self.max_online_mols = 1000
        self.offline_mols = []
        self.trans_table = set()
        self.forward_mask = []
        self.end_state = set()
        self.end2reward = {}
        self.begin_mols = set()
        self.all_mols =set()
        self.mol2idx = {}
        self.trajs = []
        self.end2traj = {}
        self.load()
        # self.evaluator= Evaluator(self.end_state)
    
    def load(self):
        data_path = f'data/offline-{self.data_size}-proxy.pkl'
        if not os.path.exists(data_path):
            print(f"数据文件 {data_path} 不存在")
            data = pickle.load(open('data/offline-proxy.pkl', 'rb'))
            data = data[:self.data_size]
            pickle.dump(data, open(data_path, 'wb'))
        else:
            with open(data_path, 'rb') as f:
                data = pickle.load(f)
        self.mask_path = self.args.mask_path + f"-{self.data_size}" + ".pkl"
        
        self.offline_mols = data
        assert len(self.offline_mols) == self.data_size
        
        cur_traj = []
        for idx, i in enumerate(self.offline_mols):
            if len(cur_traj) > 1:
                assert self.offline_mols[cur_traj[-1]][3].smiles == i[0].smiles
            cur_traj.append(idx)
            if i[4]:
                self.trajs.append(cur_traj)
                if i[3].smiles not in self.end2traj:    
                    self.end2traj[i[3].smiles] = []
                self.end2traj[i[3].smiles].append(len(self.trajs)-1)
                cur_traj = []

            self.all_mols.add(i[3].smiles)
            stems_tuple = tuple(tuple(stem) for stem in i[3].stems)
            self.mol2idx[(i[3].smiles, stems_tuple)] = idx
        print("number of trajectories:", len(self.trajs))

        for i in self.offline_mols:
            self.trans_table.add((i[0].smiles,i[3].smiles))
            if i[4]:
                self.end_state.add(i[3].smiles)
                if i[3].smiles not in self.end2reward:
                    self.end2reward[i[3].smiles] = i[2]
                elif np.abs(self.end2reward[i[3].smiles] - i[2]) > 0.1:
                    raise ValueError(f"end2reward[{i[3].smiles}] = {self.end2reward[i[3].smiles]} != {i[2]}")
            if len(i[0].stems)==0:
                self.begin_mols.add(i[3])
        self.offline_fps = [Chem.RDKFingerprint(MurckoScaffold.GetScaffoldForMol(Chem.MolFromSmiles(smile))) for smile in self.end_state]

        if os.path.exists(self.mask_path):
            with open(self.mask_path, 'rb') as f:
                self.forward_mask = pickle.load(f)
        else:
            self.process_forward_mask()
        print(len(self.offline_mols), len(self.forward_mask))
        assert len(self.offline_mols) == len(self.forward_mask)

        print('load done with data size',len(self.offline_mols))

    def _alpha_and_alpha_loss(self, log_pi: torch.Tensor):
        if self.use_automatic_entropy_tuning>0:
            alpha_loss = -(
                self.log_alpha() * (log_pi - (self.action_num_per_stem) ).detach()
            ).mean()
            alpha = self.log_alpha().exp() * self.alpha_multiplier
        else:
            alpha , alpha_loss=self.alpha_multiplier , 0
        return alpha, alpha_loss
    
    def process_forward_mask(self):
        cntt=0
        for trans in self.offline_mols:
            print('process ',cntt)
            cntt+=1
            if cntt<=len(self.forward_mask):
                continue
            p, a, r, s, d = trans
            all_mask=[]
            for stem_idx in range(len(s.stems)):
                mask = [False for _ in range(self.action_num_per_stem)]
                for block_id in range(self.action_num_per_stem):
                    new_mol = self.mdp.add_block_to(s, block_id, stem_idx)
                    if (s.smiles,new_mol.smiles) in self.trans_table:
                        mask[block_id]=True
                all_mask.append(mask)
            self.forward_mask.append(all_mask)
            if cntt%1000==0:
                with open(self.mask_path, 'wb') as f:
                    pickle.dump(self.forward_mask, f)
        with open(self.mask_path, 'wb') as f:
            pickle.dump(self.forward_mask, f)
        print('process forward mask done.')
        

    def _get(self, i, dset, gail=None):
        if ((self.sampling_model_prob > 0 and # don't sample if we don't have to
             self.train_rng.uniform() < self.sampling_model_prob)
            or len(dset) < 32):
                return self._get_sample_model(gail)
        # Sample trajectories by walking backwards from the molecules in our dataset

        # Handle possible multithreading issues when independent threads
        # add/substract from dset:
        while True:
            try:
                m = dset[i]
            except IndexError:
                i = self.train_rng.randint(0, len(dset))
                continue
            break
        if not isinstance(m, BlockMoleculeDataExtended):
            m = m[-1]
        r = m.reward
        done = 1
        samples = []
        # a sample is a tuple (parents(s), parent actions, reward(s), s, done)
        # an action is (blockidx, stemidx) or (-1, x) for 'stop'
        # so we start with the stop action, unless the molecule is already
        # a "terminal" node (if it has no stems, no actions).
        if len(m.stems):
            samples.append(((m,), ((-1, 0),), r, m, done))
            r = done = 0
        while len(m.blocks): # and go backwards
            parents, actions = zip(*self.mdp.parents(m))
            samples.append((parents, actions, r, m, done))
            r = done = 0
            m = parents[self.train_rng.randint(len(parents))]
        return samples
    
    

    def set_sampling_model(self, model, proxy_reward, weak_proxy_reward, sample_prob=0.5):
        self.sampling_model = model
        self.sampling_model_prob = sample_prob
        self.proxy_reward = proxy_reward
        self.weak_proxy_reward = weak_proxy_reward

    def _get_sample_model(self, gail=None):
        m = BlockMoleculeDataExtended()
        samples = []
        max_blocks = self.max_blocks
        trajectory_stats = []
        flag = True
        for t in range(max_blocks):
            s = self.mdp.mols2batch([self.mdp.mol2repr(m)])
            _s = deepcopy(s)
            s_o, m_o = self.sampling_model(_s)
            ## fix from run 330 onwards
            if t < self.min_blocks:
                m_o = m_o * 0 - 1000 # prevent assigning prob to stop
                                     # when we can't stop
            if 'masked' in self.args.obj:
                if t>0 and flag and m.smiles not in self.all_mols:
                    print(all_mask, action)
                    print((m_old.smiles, m.smiles), ((m_old.smiles, m.smiles) in self.trans_table))
                    print(f"m.smiles not in self.all_mols: {m.smiles}")
                    # pdb.set_trace()
                if len(m.stems)==0:
                    all_mask=[[True for _ in range(self.action_num_per_stem)]]
                else:
                    stems_tuple = tuple(tuple(stem) for stem in m.stems)
                    if (m.smiles, stems_tuple) in self.mol2idx:
                        all_mask = self.forward_mask[self.mol2idx[(m.smiles, stems_tuple)]]
                    else:
                        all_mask=[]
                        for stem_idx in range(len(m.stems)):
                            mask = [False for _ in range(self.action_num_per_stem)]
                            for block_id in range(self.action_num_per_stem):
                                new_mol = self.mdp.add_block_to(m, block_id, stem_idx)
                                if (m.smiles,new_mol.smiles) in self.trans_table:
                                    mask[block_id]=True
                            all_mask.append(mask)
                out_mask = m.smiles in self.end_state
                all_mask = torch.tensor(all_mask, dtype=torch.bool, device=self._device)
                s_o[~all_mask] = -1000
                if not out_mask and flag:
                    m_o = m_o * 0 - 1000
                    if torch.all(~all_mask):
                        flag = False
                        print(f"all_mask is all False")
            elif 'dac' in self.args.obj:
                all_mask, out_mask = gail.forward_mask([m])
                s_o[~all_mask] = -1000
                if not out_mask:
                    m_o = m_o * 0 - 1000
                    if torch.all(~all_mask):
                        flag = False
                        print(f"all_mask is all False")
            ##
            logits = torch.cat([m_o.reshape(-1), s_o.reshape(-1)])
            
            # 根据算法类型选择动作
            if 'cql' in self.args.obj:
                # CQL使用贪婪策略选择最高Q值的动作
                action = torch.distributions.Categorical(logits=logits).sample().item()
                if self.random_action_prob > 0 and self.train_rng.uniform() < self.random_action_prob:
                    action = self.train_rng.randint(int(t < self.min_blocks), logits.shape[0])
            elif 'iql' in self.args.obj:
                # IQL使用策略网络采样动作
                if hasattr(self.sampling_model, 'policy_network'):
                    stem_policy, mol_policy = self.sampling_model.get_policy(s)
                    policy_logits = torch.cat([mol_policy.reshape(-1), stem_policy.reshape(-1)])
                    action = torch.distributions.Categorical(logits=policy_logits).sample().item()
                    if self.random_action_prob > 0 and self.train_rng.uniform() < self.random_action_prob:
                        action = self.train_rng.randint(int(t < self.min_blocks), policy_logits.shape[0])
                else:
                    # 策略网络不可用时回退到Q值
                    action = torch.distributions.Categorical(logits=logits).sample().item()
                    if self.random_action_prob > 0 and self.train_rng.uniform() < self.random_action_prob:
                        action = self.train_rng.randint(int(t < self.min_blocks), logits.shape[0])
            else:
                # 原来的采样策略
                cat = torch.distributions.Categorical(logits=logits)
                action = cat.sample().item()
                if self.random_action_prob > 0 and self.train_rng.uniform() < self.random_action_prob:
                    if 'masked' not in self.args.obj and 'dac' not in self.args.obj:
                        action = self.train_rng.randint(int(t < self.min_blocks), logits.shape[0])
                    else:
                        m_o_random = m_o * 0
                        if not out_mask and flag:
                            m_o_random = m_o_random * 0 - 1000
                        s_o_random = s_o * 0
                        s_o_random[~all_mask] = -1000
                        cat = torch.distributions.Categorical(
                            logits=torch.cat([m_o_random.reshape(-1), s_o_random.reshape(-1)])
                        )
                        action = cat.sample().item()

            q = torch.cat([m_o.reshape(-1), s_o.reshape(-1)])
            trajectory_stats.append((q[action].item(), action, torch.logsumexp(q, 0).item()))
            if t >= self.min_blocks and action == 0:
                r, weak_r = self._get_reward(m)
                samples.append(((m,), ((-1,0),), weak_r, m, 1))
                break
            else:
                action = max(0, action-1)
                action = (action % self.mdp.num_blocks, action // self.mdp.num_blocks)
                m_old = m
                m = self.mdp.add_block_to(m, *action)
                if 'masked' in self.args.obj and len(m_old.stems) == 0 and m not in self.begin_mols:
                    new_m = random.choice(list(self.begin_mols))
                    m = deepcopy(new_m)
                if len(m.blocks) and not len(m.stems) or t == max_blocks - 1:
                    # can't add anything more to this mol so let's make it
                    # terminal. Note that this node's parent isn't just m,
                    # because this is a sink for all parent transitions
                    r, weak_r = self._get_reward(m)
                    samples.append((*zip(*self.mdp.parents(m)), r, m, 1))
                    break
                else:
                    samples.append((*zip(*self.mdp.parents(m)), 0, m, 0))
        p = self.mdp.mols2batch([self.mdp.mol2repr(i) for i in samples[-1][0]])
        qp = self.sampling_model(p, None)
        qsa_p = self.sampling_model.index_output_by_action(
            p, qp[0], qp[1][:, 0],
            torch.tensor(samples[-1][1], device=self._device).long())
        inflow = torch.logsumexp(qsa_p.flatten(), 0).item()
        self.sampled_mols.append((r, m, trajectory_stats, inflow))
        if self.replay_mode == 'online' or self.replay_mode == 'prioritized':
            m.reward = r
            self._add_mol_to_online(r, m, inflow)
        return samples

    def _add_mol_to_online(self, r, m, inflow):
        if self.replay_mode == 'online':
            r = r + self.train_rng.normal() * 0.01
            if len(self.online_mols) < self.max_online_mols or r > self.online_mols[0][0]:
                self.online_mols.append((r, m))
            if len(self.online_mols) > self.max_online_mols:
                self.online_mols = sorted(self.online_mols)[max(int(0.05 * self.max_online_mols), 1):]
        elif self.replay_mode == 'prioritized':
            self.online_mols.append((abs(inflow - np.log(r)), m))
            if len(self.online_mols) > self.max_online_mols * 1.1:
                self.online_mols = self.online_mols[-self.max_online_mols:]

    def _get_reward(self, m):
        rdmol = m.mol
        if rdmol is None:
            return self.R_min
        reward = self.r2r(normscore=self.proxy_reward(m))
        return reward, reward if self.weak_proxy_reward is None else self.r2r(normscore=self.weak_proxy_reward(m))

    def sample(self, n, gail=None, thread=False):
        if not thread:
            print(f"Sampling {n} samples")
            st = time.time()
        if self.replay_mode == 'dataset':
            eidx = self.train_rng.randint(0, len(self.train_mols), n)
            samples = sum((self._get(i, self.train_mols) for i in eidx), [])
        elif self.replay_mode == 'online':#tocheck
            eidx = self.train_rng.randint(0, max(1,len(self.online_mols)), n)
            samples = sum((self._get(i, self.online_mols, gail) for i in eidx), [])
        elif self.replay_mode == 'prioritized':
            if not len(self.online_mols):
                # _get will sample from the model
                samples = sum((self._get(0, self.online_mols) for i in range(n)), [])
            else:
                prio = np.float32([i[0] for i in self.online_mols])
                eidx = self.train_rng.choice(len(self.online_mols), n, False, prio/prio.sum())
                samples = sum((self._get(i, self.online_mols) for i in eidx), [])
        if not thread:
            ed = time.time()
            print(f"Sampling time: {ed - st} seconds")
        return zip(*samples)

    def evaluate(self, epoch, model, args, name="eval"):
        if name == "final":
            print("Final evaluation begins")
        st = time.time()
        avg_topk_rs, avg_topk_tanimoto, avg_topk_novelty, num_modes_above_7_0, num_modes_above_7_5, num_modes_above_8_0, \
            num_mols_above_7_0, num_mols_above_7_5, num_mols_above_8_0 = eval_mols(self.sampled_mols, self.offline_fps,
                reward_norm=args.reward_norm, reward_exp=args.reward_exp, algo="gfn")
        avg_topk_rs_recent, avg_topk_tanimoto_recent, avg_topk_novelty_recent, num_modes_above_7_0_recent, num_modes_above_7_5_recent, num_modes_above_8_0_recent, \
            num_mols_above_7_0_recent, num_mols_above_7_5_recent, num_mols_above_8_0_recent = eval_mols(self.sampled_mols[-5000:], self.offline_fps,
                reward_norm=args.reward_norm, reward_exp=args.reward_exp, algo="gfn")
        topks=[10,100,1000]

        true_log_r, pred_log_r = get_log_r(model, self, args)
        wandb.log({
            f"{name}/correlation": np.corrcoef(true_log_r, pred_log_r)[0][1],
        }, step=epoch)
            
        for topk in topks:
            wandb.log({
                f"{name}/top{topk}_reward": avg_topk_rs[topk],
                f"{name}/top{topk}_tanimoto": avg_topk_tanimoto[topk],
                f"{name}/top{topk}_reward_recent": avg_topk_rs_recent[topk],
                f"{name}/top{topk}_tanimoto_recent": avg_topk_tanimoto_recent[topk],
                f"{name}/top{topk}_novelty": avg_topk_novelty[topk],
                f"{name}/top{topk}_novelty_recent": avg_topk_novelty_recent[topk],
            },step=epoch)
        wandb.log({
            f"{name}/num_modes_above_7_0": num_modes_above_7_0,
            f"{name}/num_modes_above_7_5": num_modes_above_7_5,
            f"{name}/num_modes_above_8_0": num_modes_above_8_0,
            f"{name}/num_mols_above_7_0": num_mols_above_7_0,
            f"{name}/num_mols_above_7_5": num_mols_above_7_5,
            f"{name}/num_mols_above_8_0": num_mols_above_8_0,
            f"{name}/num_modes_above_7_0_recent": num_modes_above_7_0_recent,
            f"{name}/num_modes_above_7_5_recent": num_modes_above_7_5_recent,
            f"{name}/num_modes_above_8_0_recent": num_modes_above_8_0_recent,
            f"{name}/num_mols_above_7_0_recent": num_mols_above_7_0_recent,
            f"{name}/num_mols_above_7_5_recent": num_mols_above_7_5_recent,
            f"{name}/num_mols_above_8_0_recent": num_mols_above_8_0_recent,
        },step=epoch)
        ed = time.time()
        print(f"Evaluation time: {ed - st} seconds")
        
    def convert_to_boolean(self,nested_list):
        # 检查是否是列表
        if isinstance(nested_list, list):
            return [self.convert_to_boolean(x) for x in nested_list]
        else:
            # 将0映射为False，将1和2映射为True
            return bool(nested_list)

    def offline_sample(self, n, gail=None): 
        if gail is None:
            eidx = self.train_rng.randint(0, max(1,len(self.offline_mols)), n)
            samples = []
            masks = []
            res,resnum,resmx=0,0,0
            for i in eidx:
                s,a,r,m,done=self.offline_mols[i][0],self.offline_mols[i][1],self.offline_mols[i][2],self.offline_mols[i][3],self.offline_mols[i][4]
                samples.append(((s,), (a,), r, m, done))
                masks.extend(self.forward_mask[i])
                if len(self.forward_mask[i])==0:
                    masks.append([True for _ in range(self.action_num_per_stem)])#没有stems的在后面会多出一个stem出来，这里要加上全true
            return zip(*samples),masks
        else:
            end_states = random.choices(list(self.end2reward.keys()), weights=list(self.end2reward.values()), k=n//6)
            traj_idxs = [random.choice(self.end2traj[end_state]) for end_state in end_states]
            trajs = [self.trajs[idx] for idx in traj_idxs]
            original_end_states = [self.offline_mols[trajs[i][-1]][3] for i in range(len(trajs))]
            samples = self.batch_backward_sample(original_end_states, gail)
            return zip(*samples), None
    
    def batch_backward_sample(self, molecules, gail):
        """批量处理多个分子的backward采样"""
        all_samples = []
        active_mols = []  # 当前活跃的分子
        mol_to_samples = {}  # 存储每个分子对应的样本
        
        # 初始化，处理所有分子的终止状态
        for idx, m in enumerate(molecules):
            if not isinstance(m, BlockMoleculeDataExtended):
                m = m[-1]
            r = m.reward
            done = 1
            samples = []
            mol_to_samples[idx] = samples
            
            # 处理终止状态
            if len(m.stems):
                samples.append(((m,), ((-1, 0),), r, m, done, (m,), ((-1,0),)))
                r = done = 0
                # 只有有blocks的分子需要继续处理
                if len(m.blocks):
                    active_mols.append((idx, m))
            else:
                # 没有stems的分子直接完成
                if len(m.blocks):
                    active_mols.append((idx, m))
        
        # 批量处理active_mols直到全部处理完
        while active_mols:
            batch_parents = []
            batch_actions = []
            batch_mols = []
            mol_indices = []
            
            # 收集所有活跃分子的parents和actions
            for mol_idx, mol in active_mols:
                parents, actions = zip(*self.mdp.parents(mol))
                for p, a in zip(parents, actions):
                    batch_parents.append(p)
                    batch_actions.append(a)
                    batch_mols.append(mol)
                    mol_indices.append(mol_idx)
            
            if not batch_parents:  # 可能没有父节点了
                break
                
            # 批量计算imitation_reward
            imi_rewards = gail.imitation_reward(batch_parents, batch_actions)
            imi_masks = gail.good_reward(imi_rewards)
            
            # 将批量结果分配回各个分子
            new_active_mols = []
            processed_indices = set()
            
            start_idx = 0
            for mol_idx, mol in active_mols:
                if mol_idx in processed_indices:
                    continue
                    
                parents, actions = zip(*self.mdp.parents(mol))
                n_parents = len(parents)
                
                # 获取当前分子的imitation_reward和mask
                mol_imi_rewards = imi_rewards[start_idx:start_idx + n_parents]
                mol_imi_masks = imi_masks[start_idx:start_idx + n_parents]
                
                # 筛选有效的父节点和动作
                filtered_parents = tuple(p for i, p in enumerate(parents) if mol_imi_masks[i])
                filtered_actions = tuple(a for i, a in enumerate(actions) if mol_imi_masks[i])
                
                # 修改奖励值为-1000使无效动作不被选择
                mol_imi_rewards_masked = mol_imi_rewards.clone()
                mol_imi_rewards_masked[~mol_imi_masks] = -1000
                
                # 添加到样本中
                mol_to_samples[mol_idx].append((parents, actions, 0, mol, 0, filtered_parents, filtered_actions))
                
                # 采样下一个父节点
                cat = torch.distributions.Categorical(logits=mol_imi_rewards_masked)
                parent_idx = cat.sample().item()
                next_mol = parents[parent_idx]
                
                # 如果next_mol还有blocks，继续处理
                if len(next_mol.blocks):
                    new_active_mols.append((mol_idx, next_mol))
                
                processed_indices.add(mol_idx)
                start_idx += n_parents
            
            # 更新活跃分子列表
            active_mols = new_active_mols
        
        # 合并所有样本
        for idx in range(len(molecules)):
            if idx in mol_to_samples:
                all_samples.extend(mol_to_samples[idx])
        
        return all_samples
    
    def backward_sample(self, m, gail):
        """保留原始函数作为备份，实际使用batch_backward_sample"""
        if not isinstance(m, BlockMoleculeDataExtended):
            m = m[-1]
        r = m.reward
        done = 1
        samples = []
        # a sample is a tuple (parents(s), parent actions, reward(s), s, done)
        # an action is (blockidx, stemidx) or (-1, x) for 'stop'
        # so we start with the stop action, unless the molecule is already
        # a "terminal" node (if it has no stems, no actions).
        if len(m.stems):
            samples.append(((m,), ((-1, 0),), r, m, done, (m,), ((-1,0),)))
            r = done = 0
        while len(m.blocks): # and go backwards
            parents, actions = zip(*self.mdp.parents(m))
            r = done = 0
            imi_reward = gail.imitation_reward(parents, actions)
            imi_mask = gail.good_reward(imi_reward)
            imi_reward[~imi_mask] = -1000
            filtered_parents = tuple(p for i, p in enumerate(parents) if imi_mask[i])
            filtered_actions = tuple(a for i, a in enumerate(actions) if imi_mask[i])
            samples.append((parents, actions, r, m, done, filtered_parents, filtered_actions))
            cat = torch.distributions.Categorical(logits=imi_reward)
            parent_idx = cat.sample().item()
            m = parents[parent_idx]
        return samples
    
    def train_sample(self, n):
        end_states = random.choices(list(self.end2reward.keys()), weights=[r**self.args.gail_reward_coef for r in list(self.end2reward.values())], k=n)
        traj_idxs = [random.choice(self.end2traj[end_state]) for end_state in end_states]
        trajs = [self.trajs[idx] for idx in traj_idxs]
        samples = []
        for traj in trajs:
            for i in traj:
                samples.append(self.offline_mols[i])
        return zip(*samples)
    
    def sample2batch(self, mb):
        if self.args.obj != 'cql' and self.args.obj != 'iql':
            p, a, r, s, d, p_b, a_b = mb
        else:
            p, a, r, s, d = mb
            p_b = p
            a_b = a
        mols = (p, s)
        original_s = s
        # The batch index of each parent
        p_batch = torch.tensor(sum([[i]*len(p) for i,p in enumerate(p)], []),
                               device=self._device).long()
        p_beta_batch = torch.tensor(sum([[i]*len(p_b) for i,p_b in enumerate(p_b)], []),
                               device=self._device).long()
        # Convert all parents and states to repr. Note that this
        # concatenates all the parent lists, which is why we need
        # p_batch
        p = self.mdp.mols2batch(list(map(self.mdp.mol2repr, sum(p, ()))))#先是多个元组，然后合并成一个元组，然后转成repr，然后再转成batch
        p_beta = self.mdp.mols2batch(list(map(self.mdp.mol2repr, sum(p_b, ()))))
        s = self.mdp.mols2batch([self.mdp.mol2repr(i) for i in s])
        # Concatenate all the actions (one per parent per sample)
        a = torch.tensor(sum(a, ()), device=self._device).long()
        a_beta = torch.tensor(sum(a_b, ()), device=self._device).long()
        # rewards and dones
        r = torch.tensor(r, device=self._device).to(self.floatX)
        d = torch.tensor(d, device=self._device).to(self.floatX)
        return (p, p_batch, a, r, s, d, mols, p_beta, p_beta_batch, a_beta, original_s)

    def r2r(self, dockscore=None, normscore=None):
        if dockscore is not None:
            normscore = 4-(min(0, dockscore)-self.target_norm[0])/self.target_norm[1]
        normscore = max(self.R_min, normscore)
        return (normscore/self.reward_norm) ** self.reward_exp

    def start_online_samplers(self, n, mbsize):
        self.ready_events = [threading.Event() for i in range(n)]
        self.resume_events = [threading.Event() for i in range(n)]
        self.results = [None] * n
        def f(idx):
            while not self.stop_event.is_set():
                try:
                    data = self.sample(mbsize, thread=True)
                    self.results[idx] = self.sample2batch(data)
                except Exception as e:
                    print("Exception while sampling:")
                    print(e)
                    self.sampler_threads[idx].failed = True
                    self.sampler_threads[idx].exception = e
                    self.ready_events[idx].set()
                    break
                self.ready_events[idx].set()
                self.resume_events[idx].clear()
                self.resume_events[idx].wait()
        self.sampler_threads = [threading.Thread(target=f, args=(i,)) for i in range(n)]
        [setattr(i, 'failed', False) for i in self.sampler_threads]
        [i.start() for i in self.sampler_threads]
        round_robin_idx = [0]
        def get():
            while True:
                idx = round_robin_idx[0]
                round_robin_idx[0] = (round_robin_idx[0] + 1) % n
                if self.ready_events[idx].is_set():
                    r = self.results[idx]
                    self.ready_events[idx].clear()
                    self.resume_events[idx].set()
                    return r
                elif round_robin_idx[0] == 0:
                    time.sleep(0.001)
        return get
    
    def start_samplers(self, n, mbsize):
        self.ready_events = [threading.Event() for i in range(n)]
        self.resume_events = [threading.Event() for i in range(n)]
        self.results = [None] * n
        self.results_mask = [None] * n
        def f(idx):
            while not self.stop_event.is_set():
                try:
                    data, data_mask = self.offline_sample(mbsize)
                    self.results[idx] = self.sample2batch(data)
                    self.results_mask[idx]= data_mask
                except Exception as e:
                    print("Exception while sampling:")
                    print(e)
                    self.sampler_threads[idx].failed = True
                    self.sampler_threads[idx].exception = e
                    self.ready_events[idx].set()
                    break
                self.ready_events[idx].set()
                self.resume_events[idx].clear()
                self.resume_events[idx].wait()
        self.sampler_threads = [threading.Thread(target=f, args=(i,)) for i in range(n)]
        [setattr(i, 'failed', False) for i in self.sampler_threads]
        [i.start() for i in self.sampler_threads]
        round_robin_idx = [0]
        def get():
            while True:
                idx = round_robin_idx[0]
                round_robin_idx[0] = (round_robin_idx[0] + 1) % n
                if self.ready_events[idx].is_set():
                    r, msk = self.results[idx], self.results_mask[idx]
                    self.ready_events[idx].clear()
                    self.resume_events[idx].set()
                    return r, msk
                elif round_robin_idx[0] == 0:
                    time.sleep(0.001)
        return get

    def stop_samplers_and_join(self):
        self.stop_event.set()
        if hasattr(self, 'sampler_threads'):
          while any([i.is_alive() for i in self.sampler_threads]):
            [i.set() for i in self.resume_events]
            [i.join(0.05) for i in self.sampler_threads]

class CQLAgent(nn.Module):
    def __init__(self, nemb, nvec, out_per_stem, out_per_mol, num_conv_steps, mdp_cfg, version, min_cql_weight=1.0):
        super().__init__()
        self.nemb = nemb
        self.nvec = nvec
        self.out_per_stem = out_per_stem
        self.out_per_mol = out_per_mol
        self.num_conv_steps = num_conv_steps
        self.version = version
        self.min_cql_weight = min_cql_weight
        self.training_steps = 0
        
        self.mpnn = model_block.GraphAgent(nemb, nvec, out_per_stem, out_per_mol, num_conv_steps, mdp_cfg, version)
        
    def forward(self, graph_batch, vec_batch=None, do_stems=True):
        return self.mpnn(graph_batch, vec_batch, do_stems)
    
    def index_output_by_action(self, graph_batch, stem_out, mol_out, actions):
        return self.mpnn.index_output_by_action(graph_batch, stem_out, mol_out, actions)
    
    def sum_output(self, batch, stem_out_exp, mol_out_exp):
        return self.mpnn.sum_output(batch, stem_out_exp, mol_out_exp)

class IQLAgent(nn.Module):
    def __init__(self, nemb, nvec, out_per_stem, out_per_mol, num_conv_steps, mdp_cfg, version, tau=0.7, beta=3.0):
        super().__init__()
        self.nemb = nemb
        self.nvec = nvec
        self.out_per_stem = out_per_stem
        self.out_per_mol = out_per_mol
        self.num_conv_steps = num_conv_steps
        self.version = version
        self.tau = tau  # 分位数水平，控制策略的保守程度
        self.beta = beta  # 温度系数，控制策略优化的激进程度
        self.training_steps = 0
        
        # Q函数网络 - 与CQL相同的结构
        self.q_network = model_block.GraphAgent(nemb, nvec, out_per_stem, out_per_mol, num_conv_steps, mdp_cfg, version)
        
        # V函数网络 - 状态价值函数
        self.v_network = model_block.GraphAgent(nemb, nvec, out_per_stem, out_per_mol, num_conv_steps, mdp_cfg, version)
        
        # 策略网络（也使用相同结构）
        self.policy_network = model_block.GraphAgent(nemb, nvec, out_per_stem, out_per_mol, num_conv_steps, mdp_cfg, version)
        
    def forward(self, graph_batch, vec_batch=None, do_stems=True):
        # 主forward函数使用Q网络的输出
        return self.q_network(graph_batch, vec_batch, do_stems)
    
    def get_v(self, graph_batch, vec_batch=None, do_stems=True):
        # 获取状态值
        _, mol_out = self.v_network(graph_batch, vec_batch, do_stems)
        return mol_out
    
    def get_policy(self, graph_batch, vec_batch=None, do_stems=True):
        # 获取策略输出
        return self.policy_network(graph_batch, vec_batch, do_stems)
        
    def index_output_by_action(self, graph_batch, stem_out, mol_out, actions):
        # 使用Q网络的index_output_by_action
        return self.q_network.index_output_by_action(graph_batch, stem_out, mol_out, actions)
    
    def sum_output(self, batch, stem_out_exp, mol_out_exp):
        # 使用Q网络的sum_output
        return self.q_network.sum_output(batch, stem_out_exp, mol_out_exp)

def make_model(args, mdp, out_per_mol=1, dac=False):
    if args.repr_type == 'block_graph':
        if "qm" in args.obj and not dac:
            model = model_block.DistGraphAgent(nemb=args.nemb,
                                nvec= args.nvec,
                                       out_per_stem=mdp.num_blocks,
                                       out_per_mol=out_per_mol,
                                       num_conv_steps=args.num_conv_steps,
                                       mdp_cfg=mdp,
                                       version=args.model_version,
                                quantile_dim=args.quantile_dim,  
                                n_quantiles=args.N,
                                thompson_sampling=args.ts)
        else:
            model = model_block.GraphAgent(nemb=args.nemb,
                                        nvec=0,
                                        out_per_stem=mdp.num_blocks,
                                        out_per_mol=out_per_mol,
                                        num_conv_steps=args.num_conv_steps,
                                        mdp_cfg=mdp,
                                        version=args.model_version)
    elif args.repr_type == 'atom_graph':
        model = model_atom.MolAC_GCN(nhid=args.nemb,
                                     nvec=0,
                                     num_out_per_stem=mdp.num_blocks,
                                     num_out_per_mol=out_per_mol,
                                     num_conv_steps=args.num_conv_steps,
                                     version=args.model_version,
                                     do_nblocks=(hasattr(args,'include_nblocks')
                                                 and args.include_nblocks), dropout_rate=0.1)
    elif args.repr_type == 'morgan_fingerprint':
        raise ValueError('reimplement me')
        model = model_fingerprint.MFP_MLP(args.nemb, 3, mdp.num_blocks, 1)
    return model

def get_mol_path_graph(mol):
    #bpath = "data/blocks_fix_131.json"
    bpath = "data/blocks_PDB_105.json"
    mdp = MolMDPExtended(bpath)
    mdp.post_init(torch.device('cpu'), 'block_graph')
    mdp.build_translation_table()
    mdp.floatX = torch.float
    agraph = nx.DiGraph()
    agraph.add_node(0)
    ancestors = [mol]
    ancestor_graphs = []

    par = mdp.parents(mol)
    mstack = [i[0] for i in par]
    pstack = [[0, a] for i,a in par]
    while len(mstack):
        m = mstack.pop() #pop = last item is default index
        p, pa = pstack.pop()
        match = False
        mgraph = mdp.get_nx_graph(m)
        for ai, a in enumerate(ancestor_graphs):
            if mdp.graphs_are_isomorphic(mgraph, a):
                agraph.add_edge(p, ai+1, action=pa)
                match = True
                break
        if not match:
            agraph.add_edge(p, len(ancestors), action=pa) #I assume the original molecule = 0, 1st ancestor = 1st parent = 1
            ancestors.append(m) #so now len(ancestors) will be 2 --> and the next edge will be to the ancestor labelled 2
            ancestor_graphs.append(mgraph)
            if len(m.blocks):
                par = mdp.parents(m)
                mstack += [i[0] for i in par]
                pstack += [(len(ancestors)-1, i[1]) for i in par]

    for u, v in agraph.edges:
        c = mdp.add_block_to(ancestors[v], *agraph.edges[(u,v)]['action'])
        geq = mdp.graphs_are_isomorphic(mdp.get_nx_graph(c, true_block=True),
                                        mdp.get_nx_graph(ancestors[u], true_block=True))
        if not geq: # try to fix the action
            block, stem = agraph.edges[(u,v)]['action']
            for i in range(len(ancestors[v].stems)):
                c = mdp.add_block_to(ancestors[v], block, i)
                geq = mdp.graphs_are_isomorphic(mdp.get_nx_graph(c, true_block=True),
                                                mdp.get_nx_graph(ancestors[u], true_block=True))
                if geq:
                    agraph.edges[(u,v)]['action'] = (block, i)
                    break
        if not geq:
            raise ValueError('could not fix action')
    for u in agraph.nodes:
        agraph.nodes[u]['mol'] = ancestors[u]
    return agraph

def compute_correlation(model, mdp, args):
    device = torch.device(f'cuda:{args.cuda}')
    tf = lambda x: torch.tensor(x, device=device).to(args.floatX)
    tint = lambda x: torch.tensor(x, device=device).long()

    test_mols = pickle.load(gzip.open('data/some_mols_U_1k.pkl.gz'))
    logsoftmax = nn.LogSoftmax(0)
    logp = []
    reward = []
    numblocks = []
    for moli in (test_mols[:1000]):
        reward.append(np.log(moli[0]))
        try:
            agraph = get_mol_path_graph(moli[1])
        except:
            continue
        s = mdp.mols2batch([mdp.mol2repr(agraph.nodes[i]['mol']) for i in agraph.nodes])
        numblocks.append(len(moli[1].blocks))
        with torch.no_grad():
            stem_out_s, mol_out_s = model(s, None)  # get the mols_out_s for ALL molecules not just the end one.
            # Application of entropy coefficient
            stem_out_s = stem_out_s / args.entropy_coeff
            mol_out_s = mol_out_s / args.entropy_coeff
        per_mol_out = []
        # Compute pi(a|s)
        for j in range(len(agraph.nodes)):
            a,b = s._slice_dict['stems'][j:j+2]

            stop_allowed = len(agraph.nodes[j]['mol'].blocks) >= args.min_blocks
            mp = args.entropy_coeff * logsoftmax(torch.cat([
                stem_out_s[a:b].reshape(-1),
                # If num_blocks < min_blocks, the model is not allowed to stop
                mol_out_s[j, :1] if stop_allowed else tf([-1000])]))
            per_mol_out.append((mp[:-1].reshape((-1, stem_out_s.shape[1])), mp[-1]))

        # When the model reaches 8 blocks, it is stopped automatically. If instead it stops before
        # that, we need to take into account the STOP action's logprob
        if len(moli[1].blocks) < 8:
            stem_out_last, mol_out_last = model(mdp.mols2batch([mdp.mol2repr(moli[1])]), None)
            # Application of entropy coefficient
            stem_out_last = stem_out_last / args.entropy_coeff
            mol_out_last = mol_out_last / args.entropy_coeff
            mplast = args.entropy_coeff * logsoftmax(torch.cat([stem_out_last.reshape(-1), mol_out_last[0, :1]]))
            MSTOP = mplast[-1]

        # assign logprob to edges
        for u,v in agraph.edges:
            a = agraph.edges[u,v]['action']
            if a[0] == -1:
                agraph.edges[u,v]['logprob'] = per_mol_out[v][1]
            else:
                agraph.edges[u,v]['logprob'] = per_mol_out[v][0][a[1], a[0]]

        # propagate logprobs through the graph
        for n in list(nx.topological_sort(agraph))[::-1]: 
            for c in agraph.predecessors(n): 
                if len(moli[1].blocks) < 8 and c == 0:
                    agraph.nodes[c]['logprob'] = torch.logaddexp(
                        agraph.nodes[c].get('logprob', tf(-1000)),
                        agraph.edges[c, n]['logprob'] + agraph.nodes[n].get('logprob', 0) + MSTOP)
                else:
                    agraph.nodes[c]['logprob'] = torch.logaddexp(
                        agraph.nodes[c].get('logprob', tf(-1000)),
                        agraph.edges[c, n]['logprob'] + agraph.nodes[n].get('logprob',0))

        logp.append((moli, agraph.nodes[n]['logprob'].item())) #add the first item
    return logp

def get_log_r(model, dataset, args):
        corr_logp = compute_correlation(model, dataset.mdp, args)
        true_log_r = [np.log(corr_logp[i][0][0]) for i in range(len(corr_logp))]
        pred_log_r = [corr_logp[i][1] for i in range(len(corr_logp))]
        return true_log_r, pred_log_r

class Proxy:
    def __init__(self, args, bpath, device, weak=False):
        if weak:
            eargs = pickle.load(gzip.open(f'{args.weak_proxy_path}/info.pkl.gz'))['args']
            params = pickle.load(gzip.open(f'{args.weak_proxy_path}/best_params.pkl.gz'))
        else:
            eargs = pickle.load(gzip.open(f'{args.proxy_path}/info.pkl.gz'))['args']
            params = pickle.load(gzip.open(f'{args.proxy_path}/best_params.pkl.gz'))
        self.mdp = MolMDPExtended(bpath)
        self.mdp.post_init(device, eargs.repr_type)
        self.mdp.floatX = args.floatX
        self.proxy = make_model(eargs, self.mdp, dac=True)
        if not weak:
            super_hackish_param_map = {
                'mpnn.lin0.weight': params[0],
                'mpnn.lin0.bias': params[1],
                'mpnn.conv.bias': params[3],
                'mpnn.conv.nn.0.weight': params[4],
                'mpnn.conv.nn.0.bias': params[5],
                'mpnn.conv.nn.2.weight': params[6],
                'mpnn.conv.nn.2.bias': params[7],
                'mpnn.conv.lin.weight': params[2],
                'mpnn.gru.weight_ih_l0': params[8],
                'mpnn.gru.weight_hh_l0': params[9],
                'mpnn.gru.bias_ih_l0': params[10],
                'mpnn.gru.bias_hh_l0': params[11],
                'mpnn.lin1.weight': params[12],
                'mpnn.lin1.bias': params[13],
                'mpnn.lin2.weight': params[14],
                'mpnn.lin2.bias': params[15],
                'mpnn.set2set.lstm.weight_ih_l0': params[16],
                'mpnn.set2set.lstm.weight_hh_l0': params[17],
                'mpnn.set2set.lstm.bias_ih_l0': params[18],
                'mpnn.set2set.lstm.bias_hh_l0': params[19],
                'mpnn.lin3.weight': params[20],
                'mpnn.lin3.bias': params[21],
            }
            for k, v in super_hackish_param_map.items():
                self.proxy.get_parameter(k).data = torch.tensor(v, dtype=self.mdp.floatX)
        else:
            for a,b in zip(self.proxy.parameters(), params):
                a.data = torch.tensor(b, dtype=self.mdp.floatX)
        self.proxy.to(device)

    def __call__(self, m):
        m = self.mdp.mols2batch([self.mdp.mol2repr(m)])
        return self.proxy(m, do_stems=False)[1].item()

_stop = [None]


def train_model_with_proxy(args, model, proxy, dataset, num_steps=None, do_save=True, weak_proxy=None):
    device = torch.device(f'cuda:{args.cuda}')

    if num_steps is None:
        num_steps = args.num_iterations + 1

    tau = args.bootstrap_tau
    if args.bootstrap_tau > 0:
        target_model = deepcopy(model)

    if do_save:
        exp_dir = f'{args.save_path}/{args.obj}_{args.data_size}/'
        os.makedirs(exp_dir, exist_ok=True)

    assert (weak_proxy is None and args.obj != 'online') or (weak_proxy is not None and args.obj == 'online')
    dataset.set_sampling_model(model, proxy, weak_proxy, sample_prob=args.sample_prob)

    def save_stuff():
        if args.quick_run:
            return
        pickle.dump([i.data.cpu().numpy() for i in model.parameters()],
                    gzip.open(f'{exp_dir}/params.pkl.gz', 'wb'))

        pickle.dump(dataset.sampled_mols,
                    gzip.open(f'{exp_dir}/sampled_mols.pkl.gz', 'wb'))

    start = 0
    if args.obj == 'cql':
        opt = torch.optim.Adam(model.parameters(), args.learning_rate, weight_decay=args.weight_decay,
                           betas=(args.opt_beta, args.opt_beta2),
                           eps=args.opt_epsilon)
    elif args.obj == 'iql':
        opt_v = torch.optim.Adam(model.v_network.parameters(), args.learning_rate, weight_decay=args.weight_decay,
                           betas=(args.opt_beta, args.opt_beta2),
                           eps=args.opt_epsilon)
        opt_policy = torch.optim.Adam(model.policy_network.parameters(), args.learning_rate, weight_decay=args.weight_decay,
                           betas=(args.opt_beta, args.opt_beta2),
                           eps=args.opt_epsilon)
        opt_q = torch.optim.Adam(model.q_network.parameters(), args.learning_rate, weight_decay=args.weight_decay,
                           betas=(args.opt_beta, args.opt_beta2),
                           eps=args.opt_epsilon)

    tf = lambda x: torch.tensor(x, device=device).to(args.floatX)

    mbsize = args.mbsize

    last_losses = []

    def stop_everything():
        print('joining')
        dataset.stop_samplers_and_join()
    _stop[0] = stop_everything

    train_losses = []

    loginf = 1000 # to prevent nans
    log_reg_c = args.log_reg_c
    clip_loss = tf([args.clip_loss])
    balanced_loss = args.balanced_loss
    leaf_coef = args.leaf_coef
    
    # if args.obj == 'online':
    #     sampler =dataset.start_online_samplers(8, mbsize)

    gail=None
    
    if args.quick_run:
        args.group = 'test'
    wandb.init(project="offline-mols-proxy" if args.group == '' else "offline-mols-quick", name=f"{args.obj}_{args.data_size}_{args.seed}", config=args)

    states_visited = 0
    for i in tqdm(range(start,num_steps)):
        try:
            st = time.time()
            data, data_mask = dataset.offline_sample(mbsize, gail)
            ed = time.time()
            # print(f"Offline sampling time: {ed - st} seconds")
            p, pb, a, r, s, d, mols, p_beta, p_beta_batch, a_beta, original_s = dataset.sample2batch(data)
            # Since we sampled 'mbsize' trajectories, we're going to get
            # roughly mbsize * H (H is variable) transitions
            ntransitions = r.shape[0]
            states_visited += ntransitions
            if 'cql' in args.obj:
                # 计算当前状态的Q值
                stem_out_s, mol_out_s = model(s, None)
                # 计算父状态的Q值
                stem_out_p, mol_out_p = model(p, None)
                # 获取(s,a)对的Q值
                qsa_p = model.index_output_by_action(p, stem_out_p, mol_out_p[:, 0], a)
                
                # 采样随机动作
                batch_size = ntransitions
                num_random_actions = args.num_random_actions
                
                # 随机动作的Q值
                q_random = torch.zeros((batch_size, num_random_actions), device=device, dtype=dataset.floatX)
                
                # 为每个batch中的样本生成随机动作并计算Q值
                for k in range(num_random_actions):
                    # 为每个样本随机选择一个动作类型(停止或添加块)
                    random_actions = []
                    
                    for j in range(batch_size):
                        action = torch.randint(0, s._slice_dict['stems'][j+1] - s._slice_dict['stems'][j]+1, (1,), device=device).item()
                        if action == 0:  # 停止动作
                            random_actions.append((-1, 0))
                        else:  # 添加块动作
                            # 随机选择一个stem和block
                            action -= 1
                            stem_idx = action // dataset.mdp.num_blocks
                            block_idx = action % dataset.mdp.num_blocks
                            random_actions.append((block_idx, stem_idx))
                    
                    # 将随机动作转换为张量
                    rand_actions = torch.tensor(random_actions, device=device).long()
                    # 计算这些动作的Q值
                    q_random[:, k] = model.index_output_by_action(p, stem_out_p, mol_out_p[:, 0], rand_actions)
                
                # 计算当前策略下的最优动作的Q值
                with torch.no_grad():
                    next_q = torch.zeros(batch_size, device=device, dtype=dataset.floatX)
                    
                    for j in range(batch_size):
                        # 获取当前样本可能的所有动作的Q值
                        stem_start, stem_end = p._slice_dict['stems'][j], p._slice_dict['stems'][j+1]
                        num_stems = stem_end - stem_start
                        stem_start_s, stem_end_s = s._slice_dict['stems'][j], s._slice_dict['stems'][j+1]
                        num_stems_s = stem_end_s - stem_start_s
                        # 如果没有stems，则只有停止动作
                        if num_stems == 0:
                            next_q[j] = mol_out_s[j, 0]
                            continue
                        
                        # 收集所有可能动作的Q值
                        all_q = [mol_out_p[j, 0]]  # 停止动作的Q值
                        all_q_s = [mol_out_s[j, 0]]
                        
                        # 添加所有stems上所有块的Q值
                        for k in range(num_stems):
                            stem_q = stem_out_p[stem_start + k]
                            all_q.extend(stem_q.tolist())
                        for k in range(num_stems_s):
                            stem_q_s = stem_out_s[stem_start_s + k]
                            all_q_s.extend(stem_q_s.tolist())
                        
                        # 选择Q值最高的动作
                        next_q[j] = max(all_q_s)

                # CQL正则化项
                batch_size = q_random.shape[0]
                cql_weight = max(args.cql_min_weight, args.entropy_coeff)
                temperature = args.cql_temp

                # 对每个状态计算 logsumexp(Q(s,a')/T) - Q(s,a_data)/T
                cql_reg_per_state = torch.logsumexp(q_random / temperature, dim=1) - qsa_p / temperature

                # 对所有状态取平均值并乘以温度和权重
                cql_reg = (cql_reg_per_state.mean() * temperature * cql_weight)
                
                # 标准TD误差
                target_q = r + args.gamma * (1 - d) * next_q
                td_error = (qsa_p - target_q).pow(2)
                term_loss = (td_error * d).sum() / (d.sum() + 1e-20)
                flow_loss = (td_error * (1-d)).sum() / ((1-d).sum() + 1e-20)
                
                # 总损失
                if balanced_loss:
                    loss = term_loss * leaf_coef + flow_loss
                else:
                    loss = td_error.mean()
                loss += cql_reg
                
                opt.zero_grad()
                loss.backward(retain_graph=(not i % 50))
                if args.clip_grad > 0:
                    torch.nn.utils.clip_grad_value_(model.parameters(),
                                                args.clip_grad)
                opt.step()
                
                
                last_losses.append((loss.item(), term_loss.item(), flow_loss.item()))
                
            elif 'iql' in args.obj:
                _s = deepcopy(s)
                _p = deepcopy(p)
                # 1. 计算Q值
                stem_out_s, mol_out_s = model(_s, None)
                # 计算父状态的Q值
                stem_out_p, mol_out_p = model(_p, None)
                # 获取(s,a)对的Q值
                qsa_p = model.index_output_by_action(_p, stem_out_p, mol_out_p[:, 0], a)
                
                # 2. 计算并训练V函数
                with torch.no_grad():
                    batch_size = ntransitions
                    q_values = []
                    
                    for j in range(batch_size):
                        # 获取当前样本所有可能动作的Q值
                        stem_start, stem_end = p._slice_dict['stems'][j], p._slice_dict['stems'][j+1]
                        num_stems = stem_end - stem_start
                        
                        # 收集所有动作的Q值
                        all_q = [mol_out_p[j, 0]]  # 停止动作
                        
                        # 添加所有stems上所有块的Q值
                        for k in range(num_stems):
                            stem_q = stem_out_p[stem_start + k]
                            all_q.extend(stem_q.tolist())
                        
                        q_values.append(all_q)
                    
                    # 计算每个状态的期望Q值（用于V函数训练）
                    # 在IQL中，V(s) = expectile_tau[Q(s,a)]
                    q_target = []
                    for q_vals in q_values:
                        if len(q_vals) > 0:
                            # 使用期望值作为V函数目标
                            q_target.append(compute_expectile(torch.tensor(q_vals, device=device), model.tau))
                        else:
                            q_target.append(0.0)
                    
                    q_target = torch.tensor(q_target, device=device, dtype=dataset.floatX)
                
                # 获取V函数预测
                _p = deepcopy(p)
                v_pred = model.get_v(_p, None)[:, 0]
                
                # V函数损失 - 使用expectile回归
                v_loss = expectile_loss(v_pred, q_target, model.tau)

                opt_v.zero_grad()
                v_loss.backward()
                if args.clip_grad > 0:
                    torch.nn.utils.clip_grad_value_(model.v_network.parameters(),
                                                args.clip_grad)
                opt_v.step()
                
                # 3. 计算并训练Q函数
                # 下一状态的V值
                _s = deepcopy(s)
                next_v = model.get_v(s, None)[:, 0]
                # TD目标
                q_target = r + args.gamma * (1 - d) * next_v
                # Q函数损失
                td_error = (qsa_p - q_target).pow(2)
                term_loss = (td_error * d).sum() / (d.sum() + 1e-20)
                flow_loss = (td_error * (1-d)).sum() / ((1-d).sum() + 1e-20)
                if balanced_loss:
                    q_loss = term_loss * leaf_coef + flow_loss
                else:
                    q_loss = td_error.mean()
                
                opt_q.zero_grad()
                q_loss.backward()
                if args.clip_grad > 0:
                    torch.nn.utils.clip_grad_value_(model.q_network.parameters(),
                                                args.clip_grad)
                opt_q.step()
                
                # 4. 训练策略 (使用优势函数)
                _p = deepcopy(p)
                stem_out_policy, mol_out_policy = model.get_policy(_p, None)
                _p = deepcopy(p)
                v_pred = model.get_v(_p, None)[:, 0].detach()
                
                # 计算策略优化目标
                advantage = []
                for j in range(batch_size):
                    stem_start, stem_end = p._slice_dict['stems'][j], p._slice_dict['stems'][j+1]
                    num_stems = stem_end - stem_start
                    
                    # 直接收集张量索引，避免使用tolist()
                    all_policies = [mol_out_policy[j, 0].unsqueeze(0)]  # 保持张量格式
                    all_qs = [mol_out_p[j, 0].detach().unsqueeze(0)]  # Q值需要detach
                    
                    for k in range(num_stems):
                        all_policies.append(stem_out_policy[stem_start + k])
                        all_qs.append(stem_out_p[stem_start + k].detach())  # Q值需要detach
                    
                    # 拼接张量而不是创建新张量
                    all_policies = torch.cat(all_policies, dim=0)
                    all_qs = torch.cat(all_qs, dim=0)
                    
                    # 计算优势并保持梯度连接
                    adv = all_qs - v_pred[j]
                    weights = torch.exp(adv / model.beta)
                    # 直接在原始张量上计算log_softmax
                    log_probs = F.log_softmax(all_policies, dim=0)
                    advantage.append(-torch.mean(weights * log_probs))

                policy_loss = torch.mean(torch.stack(advantage))
                
                opt_policy.zero_grad()
                policy_loss.backward()
                if args.clip_grad > 0:
                    torch.nn.utils.clip_grad_value_(model.policy_network.parameters(),
                                                args.clip_grad)
                opt_policy.step()
                
                # 5. 总损失
                total_loss = q_loss + v_loss + policy_loss
                
                # 记录训练信息
                last_losses.append((total_loss.item(), term_loss.item(), flow_loss.item()))

            model.training_steps = i + 1
            if tau > 0:
                for _a,b in zip(model.parameters(), target_model.parameters()):
                    b.data.mul_(1-tau).add_(tau*_a)
            ed = time.time()
            # print(f"Training time: {ed - st} seconds")

            if not i % 100:
                last_losses = [np.round(np.mean(i), 3) for i in zip(*last_losses)]
                wandb.log({
                    "train/loss": last_losses[0],
                    "train/term_loss": last_losses[1],
                    "train/flow_loss": last_losses[2],
                    "train/states_visited": states_visited,
                }, step=i)
                print(i, last_losses)
                last_losses = []
                dataset.sample(1000, gail)
            if not i%args.print_interval:
                dataset.evaluate(i, model, args)
        except KeyboardInterrupt:
            print("Early stopping")
            break
    print("Final sampling")
    dataset.sample(5000, gail)
    dataset.evaluate(int(10000), model, args, name="final")
    stop_everything()
    if do_save:
        save_stuff()
    return model

def load():
    with open('offline-proxy.pkl', 'rb') as f:
        data = pickle.load(f)
    print( type(data))

def compute_expectile(x, tau):
    """正确计算expectile"""
    diff = x - x.mean()
    weight = torch.where(diff >= 0, torch.ones_like(diff) * tau, 
                         torch.ones_like(diff) * (1 - tau))
    return torch.sum(weight * x) / torch.sum(weight)

def expectile_loss(pred, target, tau):
    """计算expectile损失"""
    diff = target - pred
    weight = torch.where(diff >= 0, torch.ones_like(diff) * tau, torch.ones_like(diff) * (1 - tau))
    return torch.mean(weight * (diff ** 2))

def main(args):
    if args.seed!=-1:
        set_seed(args.seed)
        print('seed fixed to',args.seed)
    bpath = "data/blocks_PDB_105.json"
    print('load begin')
    device = torch.device(f'cuda:{args.cuda}')
    
    if 'wo' in args.obj or 'masked' in args.obj:
        args.alpha_multiplier = 0
        args.use_automatic_entropy_tuning = 0

    if args.floatX == 'float32':
        args.floatX = torch.float
    else:
        args.floatX = torch.double
    dataset = Dataset(args, bpath, device, floatX=args.floatX)
    print(args)


    mdp = dataset.mdp

    if args.obj == 'cql':
        print(args.obj)
        model = CQLAgent(nemb=args.nemb,
                        nvec=0,
                        out_per_stem=mdp.num_blocks,
                        out_per_mol=1,
                        num_conv_steps=args.num_conv_steps,
                        mdp_cfg=mdp,
                        version=args.model_version,
                        min_cql_weight=args.cql_min_weight)
    elif args.obj == 'iql':
        print(args.obj)
        model = IQLAgent(nemb=args.nemb,
                       nvec=0,
                       out_per_stem=mdp.num_blocks,
                       out_per_mol=1,
                       num_conv_steps=args.num_conv_steps,
                       mdp_cfg=mdp,
                       version=args.model_version,
                       tau=args.expectile_tau,
                       beta=args.advantage_temp)
    else:
        print("NO")
        model = make_model(args, mdp)
    model.to(args.floatX)
    model.to(device)

    proxy = Proxy(args, bpath, device)
    args.weak_proxy_path += f"-{args.data_size}"
    if args.obj == 'online':
        weak_proxy = Proxy(args, bpath, device, weak=True)
    else:
        weak_proxy = None

    train_model_with_proxy(args, model, proxy, dataset, weak_proxy=weak_proxy, do_save=True)
    print('Done.')

if __name__ == '__main__':
    args = parser.parse_args()
    main(args)


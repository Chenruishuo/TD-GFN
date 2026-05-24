import pdb
from copy import deepcopy
import torch
import numpy as np
import wandb
from torch import nn
import random
import os

class DAC(nn.Module):
    def __init__(self, args, dataset, device):
        super(DAC, self).__init__()
        from offline_mols import make_model
        self.device = device
        self.args = args
        self.dataset = dataset
        self.mdp = dataset.mdp
        self.actor=make_model(args, self.mdp, dac=True).to(self.device)
        self.discriminator=make_model(args, self.mdp, dac=True).to(self.device)
        # self.discriminator_ensemble = []
        self.discriminator_opt = torch.optim.Adam(self.discriminator.parameters(), 3*args.learning_rate, weight_decay=args.weight_decay,
                           betas=(args.opt_beta, args.opt_beta2),
                           eps=args.opt_epsilon)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), args.learning_rate, weight_decay=args.weight_decay,
                           betas=(args.opt_beta, args.opt_beta2),
                           eps=args.opt_epsilon)
        self.empirical_reward = None
        self.sigma_coef = args.sigma_coef

    def train(self):
        wandb.init(project="offline-mols-dac", config=self.args)
        for i in range(self.args.gail_epochs+1):
            print(i)
            if self.args.gail_reward_coef:
                s, a, _, _, d = self.dataset.traj_sample(self.args.mbsize//8)
            else:
                s, a, _, _, d = self.dataset.train_sample(self.args.mbsize)
            s = self.mdp.mols2batch([self.mdp.mol2repr(i) for i in s])
            a = torch.tensor(sum(a, ()), device=self.device).reshape(-1,2).long()
            # stem_slices: (batch_size)
            stem_slices = torch.tensor(s._slice_dict['stems'], dtype=torch.long, device=self.device)

            self.discriminator.train()

            with torch.no_grad():
                # stem_out_actor: (num_stems, num_actions)
                # mol_out_actor: (batch_size, 1)
                _s = deepcopy(s)
                stem_out_actor, mol_out_actor = self.actor(_s, None)
                a_sampled = []
                log_probs = []
                for j in range(stem_slices.shape[0]-1):
                    mini_stem_out_actor = stem_out_actor[stem_slices[j]:stem_slices[j+1]]
                    mini_mol_out_actor = mol_out_actor[j]
                    logits = torch.cat([mini_mol_out_actor.reshape(-1), mini_stem_out_actor.reshape(-1)])
                    cat = torch.distributions.Categorical(
                        logits=logits)
                    action = cat.sample()
                    log_prob = cat.log_prob(action)
                    log_probs.append(log_prob)
                    if action > 0:
                        action = ((action-1) % self.mdp.num_blocks, (action-1) // self.mdp.num_blocks)
                    else:
                        action = (-1, 0)
                    a_sampled.append(action)
                a_sampled = torch.tensor(a_sampled, device=self.device).long()
            _s = deepcopy(s)
            stem_out_discriminator, mol_out_discriminator = self.discriminator(_s, None)
            d_gen = self.discriminator.index_output_by_action(_s, stem_out_discriminator, mol_out_discriminator[:,0], a_sampled)
            d_expert = self.discriminator.index_output_by_action(_s, stem_out_discriminator, mol_out_discriminator[:,0], a)
            d_gen = torch.sigmoid(d_gen)
            d_expert = torch.sigmoid(d_expert)

            loss_d = - torch.log(d_expert+1e-5).mean() - torch.log(1-d_gen+1e-5).mean()
            self.discriminator_opt.zero_grad()
            loss_d.backward()
            if self.args.clip_grad > 0:
                discriminator_grad_norm = torch.nn.utils.clip_grad_norm_(self.discriminator.parameters(), self.args.clip_grad)
            self.discriminator_opt.step()
            self.discriminator.eval()

            self.actor.train()
            _s = deepcopy(s)
            stem_out_actor, mol_out_actor = self.actor(_s, None)
            a_sampled = []
            log_probs = []
            for j in range(stem_slices.shape[0]-1):
                mini_stem_out_actor = stem_out_actor[stem_slices[j]:stem_slices[j+1]]
                mini_mol_out_actor = mol_out_actor[j]
                logits = torch.cat([mini_mol_out_actor.reshape(-1), mini_stem_out_actor.reshape(-1)])
                cat = torch.distributions.Categorical(
                    logits=logits)
                action = cat.sample()
                log_prob = cat.log_prob(action)
                log_probs.append(log_prob)
                if action > 0:
                    action = ((action-1) % self.mdp.num_blocks, (action-1) // self.mdp.num_blocks)
                else:
                    action = (-1, 0)
                a_sampled.append(action)
            a_sampled = torch.tensor(a_sampled, device=self.device).long()
            _s = deepcopy(s)
            
            with torch.no_grad():
                stem_out_discriminator, mol_out_discriminator = self.discriminator(_s, None)
            
            for param in self.discriminator.parameters():
                param.requires_grad = False
                
            d_gen = self.discriminator.index_output_by_action(_s, stem_out_discriminator, mol_out_discriminator[:,0], a_sampled)
            d_gen = torch.sigmoid(d_gen)
            
            log_probs = torch.stack(log_probs)
            
            rewards = torch.log(d_gen+1e-5)-torch.log(1-d_gen+1e-5)

            loss_a = -(log_probs * rewards).mean()
            
            self.actor_opt.zero_grad()
            loss_a.backward()
            if self.args.clip_grad > 0:
                actor_grad_norm = torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.args.clip_grad)
            self.actor_opt.step()
            self.actor.eval()
            
            for param in self.discriminator.parameters():
                param.requires_grad = True

            if self.args.record_gail and i % 20 == 0:
                wandb.log({
                    "gail/discriminator_loss": loss_d.item(),
                    "gail/actor_loss": loss_a.item()
                }, step=i)
                if self.args.clip_grad > 0:
                    wandb.log({
                        "gail/discriminator_grad_norm": discriminator_grad_norm,
                        "gail/actor_grad_norm": actor_grad_norm
                    }, step=i)
        return loss_d.item(), loss_a.item()
    
    def imitation_reward(self, s, a, preprocess=True):
        if preprocess:
            _s = self.mdp.mols2batch([self.mdp.mol2repr(i) for i in s])
            _a = torch.tensor(sum(a, ()), device=self.device).reshape(-1,2).long()
        else:
            _s = deepcopy(s)
            _a = a
        stem_out_discriminator, mol_out_discriminator = self.discriminator(_s, None)
        dis_res = self.discriminator.index_output_by_action(_s, stem_out_discriminator, mol_out_discriminator[:,0], _a)
        dis_res = torch.sigmoid(dis_res)
        return torch.log((dis_res+1e-5)/(1-dis_res+1e-5))
    
    def actor_forward(self, s):
        _s = self.mdp.mols2batch([self.mdp.mol2repr(i) for i in s])
        stem_out_actor, mol_out_actor = self.actor(_s, None)
        return stem_out_actor, mol_out_actor

    def save_model(self, path):
        torch.save({
            'actor': self.actor.state_dict(),
            'discriminator': self.discriminator.state_dict(),
            'actor_opt': self.actor_opt.state_dict(),
            'discriminator_opt': self.discriminator_opt.state_dict(),
            'empirical_reward': self.empirical_reward
        }, path)

    def load_model(self, path):
        data = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(data['actor'])
        self.discriminator.load_state_dict(data['discriminator'])
        self.actor_opt.load_state_dict(data['actor_opt'])
        self.discriminator_opt.load_state_dict(data['discriminator_opt'])
        self.empirical_reward = data['empirical_reward']

    def good_reward(self, r):
        return r > self.empirical_reward['gen'][0]-self.args.sigma_coef*self.empirical_reward['gen'][1]
    
    def forward_mask(self, s, preprocess=False):
        _s = self.mdp.mols2batch([self.mdp.mol2repr(i) for i in s])
        stem_out_discriminator, mol_out_discriminator = self.discriminator(_s, None)
        stem_out_discriminator = torch.sigmoid(stem_out_discriminator)
        mol_out_discriminator = torch.sigmoid(mol_out_discriminator)
        action_out = torch.log((stem_out_discriminator+1e-5)/(1-stem_out_discriminator+1e-5))
        end_action_out = torch.log((mol_out_discriminator+1e-5)/(1-mol_out_discriminator+1e-5))
        action_mask = self.good_reward(action_out)
        end_action_mask = self.good_reward(end_action_out)
        return action_mask, end_action_mask

    
    def test_imitation(self, gail_dir):
        if self.args.gail_reward_coef:
            s, a, _, ms, _ = self.dataset.traj_sample(self.args.mbsize)
        else:
            s, a, _, ms, _ = self.dataset.train_sample(self.args.mbsize*8)
        s = self.mdp.mols2batch([self.mdp.mol2repr(i) for i in s])
        a = torch.tensor(sum(a, ()), device=self.device).reshape(-1,2).long()
        p_a = []
        for m in ms:
            p_a.append(tuple(zip(*self.mdp.parents(m))))
        pp, aa = zip(*p_a)
        pp = self.mdp.mols2batch(list(map(self.mdp.mol2repr, sum(pp, ()))))
        aa = torch.tensor(sum(aa, ()), device=self.device).long()
        # stem_slices: (batch_size)
        stem_slices = torch.tensor(s._slice_dict['stems'], dtype=torch.long, device=self.device)

        _s = deepcopy(s)
        stem_out_actor, mol_out_actor = self.actor(_s, None)
        a_sampled = []
        log_probs = []
        for j in range(stem_slices.shape[0]-1):
            mini_stem_out_actor = stem_out_actor[stem_slices[j]:stem_slices[j+1]]
            mini_mol_out_actor = mol_out_actor[j]
            logits = torch.cat([mini_mol_out_actor.reshape(-1), mini_stem_out_actor.reshape(-1)])
            cat = torch.distributions.Categorical(
                logits=logits)
            action = cat.sample()
            log_prob = cat.log_prob(action)
            log_probs.append(log_prob)
            if action > 0:
                action = ((action-1) % self.mdp.num_blocks, (action-1) // self.mdp.num_blocks)
            else:
                action = (-1, 0)
            a_sampled.append(action)
        a_sampled = torch.tensor(a_sampled, device=self.device).long()

        a_random = []
        for j in range(stem_slices.shape[0]-1):
            action = random.randint(-1, (stem_slices[j+1]-stem_slices[j])*self.mdp.num_blocks-1)
            if action == -1:
                a_random.append([-1, 0])
            else:
                a_random.append([action % self.mdp.num_blocks, action // self.mdp.num_blocks])
        a_random = torch.tensor(a_random, device=self.device).long()

        gen_reward = self.imitation_reward(s, a_sampled, preprocess=False)
        real_reward = self.imitation_reward(s, a, preprocess=False)
        random_reward = self.imitation_reward(s, a_random, preprocess=False)
        parent_reward = self.imitation_reward(pp, aa, preprocess=False)
        
        self.empirical_reward = \
            {'real': (real_reward.mean().item(), real_reward.std().item()),
            'gen': (gen_reward.mean().item(), gen_reward.std().item()),
            'random': (random_reward.mean().item(), random_reward.std().item())}
        
        if self.args.record_gail:
            print('Real reward:', real_reward.mean().item(), real_reward.std().item())
            print('Gen reward:', gen_reward.mean().item(), gen_reward.std().item())
            print('Random reward:', random_reward.mean().item(), random_reward.std().item())
            
            print("True actions good percentage:", self.good_reward(real_reward).float().mean().item())
            print("Gen actions good percentage:", self.good_reward(gen_reward).float().mean().item())
            print("All actions good percentage:", self.good_reward(random_reward).float().mean().item())
            print("All parent good percentage:", self.good_reward(parent_reward).float().mean().item())

            model_info_path = os.path.join(gail_dir, f"{self.args.seed}.txt")
            with open(model_info_path, 'w') as f:
                f.write(f"Real reward: {real_reward.mean().item()} +/- {real_reward.std().item()}\n")
                f.write(f"Gen reward: {gen_reward.mean().item()} +/- {gen_reward.std().item()}\n")
                f.write(f"Random reward: {random_reward.mean().item()} +/- {random_reward.std().item()}\n")
                f.write(f"True actions good percentage: {self.good_reward(real_reward).float().mean().item()}\n")
                f.write(f"Gen actions good percentage: {self.good_reward(gen_reward).float().mean().item()}\n")
                f.write(f"All actions good percentage: {self.good_reward(random_reward).float().mean().item()}\n")
                f.write(f"All parent good percentage: {self.good_reward(parent_reward).float().mean().item()}\n")

class BC(nn.Module):
    def __init__(self, args, dataset, device):
        super(BC, self).__init__()
        from offline_mols import make_model
        self.device = device
        self.args = args
        self.dataset = dataset
        self.mdp = dataset.mdp
        self.actor=make_model(args, self.mdp, dac=True).to(self.device)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), args.learning_rate, weight_decay=args.weight_decay,
                           betas=(args.opt_beta, args.opt_beta2),
                           eps=args.opt_epsilon)

    def train(self):
        wandb.init(project="offline-mols-bc", config=self.args)
        for i in range(self.args.gail_epochs+1):
            print(i)
            s, a, _, _, d = self.dataset.train_sample(self.args.mbsize)
            s = self.mdp.mols2batch([self.mdp.mol2repr(i) for i in s])
            a = torch.tensor(sum(a, ()), device=self.device).reshape(-1,2).long()
            # stem_slices: (batch_size)
            stem_slices = torch.tensor(s._slice_dict['stems'], dtype=torch.long, device=self.device)

            # 真实动作转换为网络输出空间的标签
            action_labels = []
            for j in range(len(a)):
                if a[j][0] == -1:  # 结束动作
                    label = 0
                else:  # 正常动作，需要映射回索引
                    label = a[j][0] + a[j][1] * self.mdp.num_blocks + 1
                action_labels.append(label)
            action_labels = torch.tensor(action_labels, device=self.device).long()

            self.actor.train()
            _s = deepcopy(s)
            stem_out_actor, mol_out_actor = self.actor(_s, None)
            
            all_losses = []
            # 计算每个样本的交叉熵损失
            for j in range(stem_slices.shape[0]-1):
                mini_stem_out_actor = stem_out_actor[stem_slices[j]:stem_slices[j+1]]
                mini_mol_out_actor = mol_out_actor[j]
                
                # 合并结束动作和普通动作的logits
                logits = torch.cat([mini_mol_out_actor.reshape(-1), mini_stem_out_actor.reshape(-1)])
                
                # 计算当前样本的交叉熵损失
                loss = nn.CrossEntropyLoss()(logits.unsqueeze(0), action_labels[j].unsqueeze(0))
                all_losses.append(loss)
            
            # 合并所有损失
            loss_a = torch.stack(all_losses).mean()
            
            # 更新网络参数
            self.actor_opt.zero_grad()
            loss_a.backward()
            if self.args.clip_grad > 0:
                actor_grad_norm = torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.args.clip_grad)
            self.actor_opt.step()
            self.actor.eval()

            # 记录训练信息
            if self.args.record_gail and i % 20 == 0:
                wandb.log({
                    "bc/actor_loss": loss_a.item()
                }, step=i)
                if self.args.clip_grad > 0:
                    wandb.log({
                        "bc/actor_grad_norm": actor_grad_norm
                    }, step=i)
        return loss_a.item()
    
    def actor_forward(self, s):
        _s = self.mdp.mols2batch([self.mdp.mol2repr(i) for i in s])
        stem_out_actor, mol_out_actor = self.actor(_s, None)
        return stem_out_actor, mol_out_actor

    def save_model(self, path):
        torch.save({
            'actor': self.actor.state_dict(),
            'actor_opt': self.actor_opt.state_dict(),
        }, path)

    def load_model(self, path):
        data = torch.load(path)
        self.actor.load_state_dict(data['actor'])
        self.actor_opt.load_state_dict(data['actor_opt'])
        
    def test_imitation(self, bc_dir):
        s, a, _, ms, _ = self.dataset.train_sample(self.args.mbsize*8)
        s = self.mdp.mols2batch([self.mdp.mol2repr(i) for i in s])
        a = torch.tensor(sum(a, ()), device=self.device).reshape(-1,2).long()
        # stem_slices: (batch_size)
        stem_slices = torch.tensor(s._slice_dict['stems'], dtype=torch.long, device=self.device)

        # 真实动作转换为网络输出空间的标签
        action_labels = []
        for j in range(len(a)):
            if a[j][0] == -1:  # 结束动作
                label = 0
            else:  # 正常动作，需要映射回索引
                label = a[j][0] + a[j][1] * self.mdp.num_blocks + 1
            action_labels.append(label)
        action_labels = torch.tensor(action_labels, device=self.device).long()

        # 计算模型在测试集上的准确率
        _s = deepcopy(s)
        stem_out_actor, mol_out_actor = self.actor(_s, None)
        
        correct = 0
        total = 0
        
        for j in range(stem_slices.shape[0]-1):
            mini_stem_out_actor = stem_out_actor[stem_slices[j]:stem_slices[j+1]]
            mini_mol_out_actor = mol_out_actor[j]
            
            # 合并结束动作和普通动作的logits
            logits = torch.cat([mini_mol_out_actor.reshape(-1), mini_stem_out_actor.reshape(-1)])
            
            # 获取预测结果
            pred = logits.argmax().item()
            
            # 检查是否预测正确
            if pred == action_labels[j].item():
                correct += 1
            total += 1
                
        accuracy = correct / total if total > 0 else 0
        
        if self.args.record_gail:
            print(f"BC测试准确率: {accuracy:.4f}")

            model_info_path = os.path.join(bc_dir, f"{self.args.seed}.txt")
            with open(model_info_path, 'w') as f:
                f.write(f"BC测试准确率: {accuracy:.4f}\n")
                
        return accuracy

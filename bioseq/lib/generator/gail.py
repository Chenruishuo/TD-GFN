import torch
import torch.nn as nn
from lib.model.mlp import MLP
import torch.nn.functional as F
from torch.distributions import Categorical
import copy

class GAIL(nn.Module):
    def __init__(self, args, tokenizer):
        super(GAIL, self).__init__()
        self.tokenizer=tokenizer
        self.device=torch.device(args.device)
        self.num_tokens = args.vocab_size
        self.max_len = args.gen_max_len
        self.actor_lr = args.gen_learning_rate
        self.disc_lr = self.actor_lr * 3
        self.args = args
        self.device = args.device
        self.actor=MLP(num_tokens=self.num_tokens, 
                            num_outputs=self.num_tokens, 
                            num_hid=args.gen_num_hidden,
                            num_layers=2,
                            max_len=self.max_len,
                            dropout=0,
                            partition_init=args.gen_partition_init,
                            causal=args.gen_do_explicit_Z).to(self.device)
        if 'pro' in args.save_gail_path:
            self.discriminator=nn.Sequential(
                        MLP(num_tokens=self.num_tokens, 
                                num_outputs=1, 
                                num_hid=[args.gen_num_hidden, args.gen_num_hidden*2, args.gen_num_hidden*2, args.gen_num_hidden],
                                num_layers=3,
                                max_len=self.max_len+1,
                                dropout=0,
                                partition_init=args.gen_partition_init,
                                causal=args.gen_do_explicit_Z),
                        nn.Sigmoid()
                    ).to(self.device)
        else:
            self.discriminator=nn.Sequential(
                        MLP(num_tokens=self.num_tokens, 
                                num_outputs=1, 
                                num_hid=args.gen_num_hidden,
                                num_layers=2,
                                max_len=self.max_len+1,
                                dropout=0,
                                partition_init=args.gen_partition_init,
                                causal=args.gen_do_explicit_Z),
                        nn.Sigmoid()
                    ).to(self.device)
        self.discriminators = []
        
        # self.discriminator_ensemble = []
        self.discriminator_opt = torch.optim.Adam(self.discriminator.parameters(), lr=self.disc_lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=self.actor_lr)
    
    def preprocess_state(self, input_batch):
        s = self.tokenizer.process(sum(input_batch["traj_states"], [])).to(self.device)
        if self.args.gen_model_type == "mlp":
            inp_x = F.one_hot(s, num_classes=self.num_tokens+1)[:, :, :-1].to(torch.float32)
            inp = torch.zeros(s.shape[0], self.max_len, self.num_tokens)
            inp[:, :inp_x.shape[1], :] = inp_x
            s = inp.reshape(s.shape[0], -1).to(self.device).detach()
        a = torch.tensor(sum(input_batch["traj_actions"], [])).to(self.device)
        r = torch.tensor(sum(input_batch["traj_rewards"], [])).to(self.device).clamp(min=0)
        d = torch.tensor(sum(input_batch["traj_dones"], [])).to(self.device)
        # print(input_batch["masks"])
        masks = torch.tensor(sum(input_batch["masks"], [])).to(self.device)
        tidx = [[-2]]
        # The index of s in the concatenated trajectories
        for i in input_batch["traj_states"]:
            tidx.append(torch.arange(len(i) - 1) + tidx[-1][-1] + 2)
        tidx = torch.cat(tidx[1:]).to(self.device)
        return s, a, r, d, tidx, masks
    
    def train_step(self, input_batch):
        batch = self.preprocess_state(input_batch)
        s, a, _, _, tidx, _ = batch
        s = s[tidx]
        a = F.one_hot(a.long(), num_classes=self.num_tokens).to(self.device)
    
        self.discriminator.train()

        with torch.no_grad():
            a_sampled = Categorical(logits=self.actor(s)).sample()
            a_sampled = F.one_hot(a_sampled.long(), num_classes=self.num_tokens)
        
        expert_sa = torch.cat([s, a], dim=-1)
        gen_sa = torch.cat([s, a_sampled], dim=-1)

        d_expert = self.discriminator(expert_sa)
        d_gen = self.discriminator(gen_sa)

        loss_d = - torch.log(d_expert+1e-5).mean() - torch.log(1-d_gen+1e-5).mean()
        self.discriminator_opt.zero_grad()
        loss_d.backward()
        discriminator_grad_norm = torch.nn.utils.clip_grad_norm_(self.discriminator.parameters(), self.args.gen_clip)
        self.discriminator_opt.step()
        self.discriminator.eval()

        self.actor.train()
        actor_logits = self.actor(s)
        a_gen = torch.nn.functional.gumbel_softmax(logits=actor_logits, hard=False, dim=-1)
        # a_gen = torch.softmax(actor_logits, dim=-1)
        gen_sa = torch.cat([s, a_gen], dim=-1)

        for param in self.discriminator.parameters():
            param.requires_grad = False
        d_gen = self.discriminator(gen_sa)
        loss_a = torch.log(1 - d_gen+1e-5).mean()
        self.actor_opt.zero_grad()
        loss_a.backward()
        actor_grad_norm = torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.args.gen_clip)
        self.actor_opt.step()
        self.actor.eval()
        for param in self.discriminator.parameters():
            param.requires_grad = True

        return {"discriminator_loss": loss_d.item(), "discriminator_grad_norm": discriminator_grad_norm,
                "actor_loss": loss_a.item(), "actor_grad_norm": actor_grad_norm}   
    
    def imitation_reward(self, s, a, ensemble=False):
        sa = torch.cat([s, a], dim=-1)
        if not ensemble:
            dis_res = self.discriminators[-1](sa)
        if ensemble:
            dis_res = 0
            for dis in self.discriminators:
                dis_res += dis(sa)
            dis_res /= len(self.discriminators)
        return -torch.log(1-dis_res+1e-5)
    
    def actor_forward(self, s):
        return self.actor(s)

    def save_model(self, path):
        dict_to_save = {
            'model_state_dict': self.state_dict(),
            'discriminators': self.discriminators
        }
        torch.save(dict_to_save, path)

    def load_model(self, path):
        checkpoint = torch.load(path)
        self.load_state_dict(checkpoint['model_state_dict'])
        self.discriminators = checkpoint['discriminators'][:(self.args.gail_epochs+1)//self.args.ensemble_steps]
        for dis in self.discriminators:
            dis.to(self.device)

    def test_imitation(self, input_batch, ensemble=False):
        batch = self.preprocess_state(input_batch)
        s, a, _, _, tidx, _ = batch
        s = s[tidx]
        a_expert = F.one_hot(a.long(), num_classes=self.num_tokens).to(self.device)
        with torch.no_grad():
            a_sampled = Categorical(logits=self.actor(s)).sample()
            a_sampled = F.one_hot(a_sampled.long(), num_classes=self.num_tokens)
        
        a_random = torch.randint(0, self.num_tokens, a.shape).to(self.device)
        a_random = F.one_hot(a_random, num_classes=self.num_tokens)

        real_reward = self.imitation_reward(s, a_expert, ensemble)
        gen_reward = self.imitation_reward(s, a_sampled, ensemble)
        random_reward = self.imitation_reward(s, a_random, ensemble)

        self.empirical_reward = {
            'real':(real_reward.mean().item(), real_reward.std().item()),
            'gen':(gen_reward.mean().item(), gen_reward.std().item()),
            'random':(random_reward.mean().item(), random_reward.std().item())
        }
        if self.args.record_gail:
            print('real reward:', real_reward.mean().item(), real_reward.std().item())
            print('gen reward:', gen_reward.mean().item(), gen_reward.std().item())
            print('random reward:', random_reward.mean().item(), random_reward.std().item())
            real_mask = self.good_reward(real_reward)
            # test_mask = self.get_mask(s, ensemble=ensemble) #(B, num_tokens)
            # real_mask_test = test_mask.gather(1, a.unsqueeze(-1).long())
            # print(torch.equal(real_mask, real_mask_test))
            gen_mask = self.good_reward(gen_reward)
            random_mask = self.good_reward(random_reward)
            print('True action good pct:',real_mask.float().mean().item())
            print('Gen action good pct:',gen_mask.float().mean().item())
            print('Random action good pct:',random_mask.float().mean().item())

    def good_reward(self, r):
        return r > self.empirical_reward['real'][0]-self.args.sigma_coef*self.empirical_reward['real'][1]
    
    def get_mask(self, s, preprocess=False, ensemble=False):
        # s.shape:(batch_size, self.num_tokens * self.max_len)
        if preprocess:
            inp_x = F.one_hot(s, num_classes=self.num_tokens+1)[:, :, :-1].to(torch.float32)
            inp = torch.zeros(s.shape[0], self.max_len, self.num_tokens)
            inp[:, :inp_x.shape[1], :] = inp_x
            s = inp.reshape(s.shape[0], -1).to(self.device).detach()
        s_repeat = torch.repeat_interleave(s, self.num_tokens, dim=0)
        a = torch.zeros((s.shape[0], self.num_tokens, self.num_tokens), device=self.device)
        a[:,...] = torch.eye(self.num_tokens, device=self.device)
        reward = self.imitation_reward(s_repeat, a.view(-1, self.num_tokens), ensemble)
        reward = reward.view(s.shape[0], self.num_tokens)
        mask = self.good_reward(reward)
        return mask
    
    def save_discriminator(self):
        self.discriminators.append(copy.deepcopy(self.discriminator))


class DAC(nn.Module):
    def __init__(self, args, tokenizer):
        super(DAC, self).__init__()
        self.tokenizer=tokenizer
        self.device=torch.device(args.device)
        self.num_tokens = args.vocab_size
        self.max_len = args.gen_max_len
        self.actor_lr = args.gen_learning_rate
        self.disc_lr = self.actor_lr * 3
        self.args = args
        self.device = args.device
        self.actor=MLP(num_tokens=self.num_tokens, 
                            num_outputs=self.num_tokens, 
                            num_hid=args.gen_num_hidden,
                            num_layers=2,
                            max_len=self.max_len,
                            dropout=0,
                            partition_init=args.gen_partition_init,
                            causal=args.gen_do_explicit_Z).to(self.device)
        if 'pro' in args.save_gail_path:
            self.discriminator=nn.Sequential(
                        MLP(num_tokens=self.num_tokens, 
                                num_outputs=1, 
                                num_hid=[args.gen_num_hidden, args.gen_num_hidden*2, args.gen_num_hidden*2, args.gen_num_hidden],
                                num_layers=3,
                                max_len=self.max_len+1,
                                dropout=0,
                                partition_init=args.gen_partition_init,
                                causal=args.gen_do_explicit_Z),
                        nn.Sigmoid()
                    ).to(self.device)
        else:
            self.discriminator=nn.Sequential(
                        MLP(num_tokens=self.num_tokens, 
                                num_outputs=1, 
                                num_hid=args.gen_num_hidden,
                                num_layers=2,
                                max_len=self.max_len+1,
                                dropout=0,
                                partition_init=args.gen_partition_init,
                                causal=args.gen_do_explicit_Z),
                        nn.Sigmoid()
                    ).to(self.device)
        self.discriminators = []
        
        # self.discriminator_ensemble = []
        self.discriminator_opt = torch.optim.Adam(self.discriminator.parameters(), lr=self.disc_lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=self.actor_lr)
    
    def preprocess_state(self, input_batch):
        s = self.tokenizer.process(sum(input_batch["traj_states"], [])).to(self.device)
        if self.args.gen_model_type == "mlp":
            inp_x = F.one_hot(s, num_classes=self.num_tokens+1)[:, :, :-1].to(torch.float32)
            inp = torch.zeros(s.shape[0], self.max_len, self.num_tokens)
            inp[:, :inp_x.shape[1], :] = inp_x
            s = inp.reshape(s.shape[0], -1).to(self.device).detach()
        a = torch.tensor(sum(input_batch["traj_actions"], [])).to(self.device)
        r = torch.tensor(sum(input_batch["traj_rewards"], [])).to(self.device).clamp(min=0)
        d = torch.tensor(sum(input_batch["traj_dones"], [])).to(self.device)
        # print(input_batch["masks"])
        masks = torch.tensor(sum(input_batch["masks"], [])).to(self.device)
        tidx = [[-2]]
        # The index of s in the concatenated trajectories
        for i in input_batch["traj_states"]:
            tidx.append(torch.arange(len(i) - 1) + tidx[-1][-1] + 2)
        tidx = torch.cat(tidx[1:]).to(self.device)
        return s, a, r, d, tidx, masks
    
    def train_step(self, input_batch):
        batch = self.preprocess_state(input_batch)
        s, a, _, _, tidx, _ = batch
        s = s[tidx]
        a = F.one_hot(a.long(), num_classes=self.num_tokens).to(self.device)
    
        self.discriminator.train()

        with torch.no_grad():
            a_sampled = Categorical(logits=self.actor(s)).sample()
            a_sampled = F.one_hot(a_sampled.long(), num_classes=self.num_tokens)
        
        expert_sa = torch.cat([s, a], dim=-1)
        gen_sa = torch.cat([s, a_sampled], dim=-1)

        d_expert = self.discriminator(expert_sa)
        d_gen = self.discriminator(gen_sa)

        loss_d = - torch.log(d_expert+1e-5).mean() - torch.log(1-d_gen+1e-5).mean()
        self.discriminator_opt.zero_grad()
        loss_d.backward()
        discriminator_grad_norm = torch.nn.utils.clip_grad_norm_(self.discriminator.parameters(), self.args.gen_clip)
        self.discriminator_opt.step()
        self.discriminator.eval()

        self.actor.train()
        actor_logits = self.actor(s)
        a_gen = torch.nn.functional.gumbel_softmax(logits=actor_logits, hard=False, dim=-1)
        # a_gen = torch.softmax(actor_logits, dim=-1)
        gen_sa = torch.cat([s, a_gen], dim=-1)

        for param in self.discriminator.parameters():
            param.requires_grad = False
        d_gen = self.discriminator(gen_sa)
        loss_a = torch.log((1 - d_gen+1e-5)/(d_gen+1e-5)).mean()
        self.actor_opt.zero_grad()
        loss_a.backward()
        actor_grad_norm = torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.args.gen_clip)
        self.actor_opt.step()
        self.actor.eval()
        for param in self.discriminator.parameters():
            param.requires_grad = True

        return {"discriminator_loss": loss_d.item(), "discriminator_grad_norm": discriminator_grad_norm,
                "actor_loss": loss_a.item(), "actor_grad_norm": actor_grad_norm}   
    
    def imitation_reward(self, s, a, ensemble=False):
        sa = torch.cat([s, a], dim=-1)
        if not ensemble:
            dis_res = self.discriminators[-1](sa)
        if ensemble:
            dis_res = 0
            for dis in self.discriminators:
                dis_res += dis(sa)
            dis_res /= len(self.discriminators)
        return torch.log((dis_res+1e-5)/(1-dis_res+1e-5))
    
    def actor_forward(self, s):
        return self.actor(s)
    
    def forward(self, x, lens, return_all=False, coef=1, pad=2):
        if self.args.gen_model_type == "mlp":
            inp_x = F.one_hot(x, num_classes=self.num_tokens+1)[:, :, :-1].to(torch.float32)
            inp = torch.zeros(x.shape[0], self.max_len, self.num_tokens)
            inp[:, :inp_x.shape[1], :] = inp_x
            inp = inp.reshape(x.shape[0], -1).to(self.device)
            out = self.actor(inp, None, lens=lens, return_all=return_all, offline=False) * coef
            return out    
        out = self.actor(x.swapaxes(0,1), x.eq(pad), lens=lens, return_all=return_all) * coef
        return out

    def save_model(self, path):
        dict_to_save = {
            'model_state_dict': self.state_dict(),
            'discriminators': self.discriminators
        }
        torch.save(dict_to_save, path)

    def load_model(self, path):
        checkpoint = torch.load(path)
        self.load_state_dict(checkpoint['model_state_dict'])
        self.discriminators = checkpoint['discriminators'][:(self.args.gail_epochs+1)//self.args.ensemble_steps]
        for dis in self.discriminators:
            dis.to(self.device)

    def test_imitation(self, input_batch, ensemble=False):
        batch = self.preprocess_state(input_batch)
        s, a, _, _, tidx, _ = batch
        s = s[tidx]
        a_expert = F.one_hot(a.long(), num_classes=self.num_tokens).to(self.device)
        with torch.no_grad():
            a_sampled = Categorical(logits=self.actor(s)).sample()
            a_sampled = F.one_hot(a_sampled.long(), num_classes=self.num_tokens)
        
        a_random = torch.randint(0, self.num_tokens, a.shape).to(self.device)
        a_random = F.one_hot(a_random, num_classes=self.num_tokens)

        real_reward = self.imitation_reward(s, a_expert, ensemble)
        gen_reward = self.imitation_reward(s, a_sampled, ensemble)
        random_reward = self.imitation_reward(s, a_random, ensemble)

        self.empirical_reward = {
            'real':(real_reward.mean().item(), real_reward.std().item()),
            'gen':(gen_reward.mean().item(), gen_reward.std().item()),
            'random':(random_reward.mean().item(), random_reward.std().item())
        }
        if self.args.record_gail:
            print('real reward:', real_reward.mean().item(), real_reward.std().item())
            print('gen reward:', gen_reward.mean().item(), gen_reward.std().item())
            print('random reward:', random_reward.mean().item(), random_reward.std().item())
            real_mask = self.good_reward(real_reward)
            # test_mask = self.get_mask(s, ensemble=ensemble) #(B, num_tokens)
            # real_mask_test = test_mask.gather(1, a.unsqueeze(-1).long())
            # print(torch.equal(real_mask, real_mask_test))
            gen_mask = self.good_reward(gen_reward)
            random_mask = self.good_reward(random_reward)
            print('True action good pct:',real_mask.float().mean().item())
            print('Gen action good pct:',gen_mask.float().mean().item())
            print('Random action good pct:',random_mask.float().mean().item())

    def good_reward(self, r):
        return r > self.empirical_reward['real'][0]-self.args.sigma_coef*self.empirical_reward['real'][1]
    
    def get_mask(self, s, preprocess=False, ensemble=False):
        # s.shape:(batch_size, self.num_tokens * self.max_len)
        if preprocess:
            inp_x = F.one_hot(s, num_classes=self.num_tokens+1)[:, :, :-1].to(torch.float32)
            inp = torch.zeros(s.shape[0], self.max_len, self.num_tokens)
            inp[:, :inp_x.shape[1], :] = inp_x
            s = inp.reshape(s.shape[0], -1).to(self.device).detach()
        s_repeat = torch.repeat_interleave(s, self.num_tokens, dim=0)
        a = torch.zeros((s.shape[0], self.num_tokens, self.num_tokens), device=self.device)
        a[:,...] = torch.eye(self.num_tokens, device=self.device)
        reward = self.imitation_reward(s_repeat, a.view(-1, self.num_tokens), ensemble)
        reward = reward.view(s.shape[0], self.num_tokens)
        mask = self.good_reward(reward)
        return mask
    
    def save_discriminator(self):
        self.discriminators.append(copy.deepcopy(self.discriminator))

class BC(nn.Module):
    def __init__(self, args, tokenizer):
        super(BC, self).__init__()
        self.tokenizer=tokenizer
        self.device=torch.device(args.device)
        self.num_tokens = args.vocab_size
        self.max_len = args.gen_max_len
        self.actor_lr = args.gen_learning_rate
        self.args = args
        self.device = args.device
        self.actor=MLP(num_tokens=self.num_tokens, 
                            num_outputs=self.num_tokens, 
                            num_hid=args.gen_num_hidden,
                            num_layers=2,
                            max_len=self.max_len,
                            dropout=0,
                            partition_init=args.gen_partition_init,
                            causal=args.gen_do_explicit_Z).to(self.device)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=self.actor_lr)
    
    def preprocess_state(self, input_batch):
        s = self.tokenizer.process(sum(input_batch["traj_states"], [])).to(self.device)
        if self.args.gen_model_type == "mlp":
            inp_x = F.one_hot(s, num_classes=self.num_tokens+1)[:, :, :-1].to(torch.float32)
            inp = torch.zeros(s.shape[0], self.max_len, self.num_tokens)
            inp[:, :inp_x.shape[1], :] = inp_x
            s = inp.reshape(s.shape[0], -1).to(self.device).detach()
        a = torch.tensor(sum(input_batch["traj_actions"], [])).to(self.device)
        r = torch.tensor(sum(input_batch["traj_rewards"], [])).to(self.device).clamp(min=0)
        d = torch.tensor(sum(input_batch["traj_dones"], [])).to(self.device)
        # print(input_batch["masks"])
        masks = torch.tensor(sum(input_batch["masks"], [])).to(self.device)
        tidx = [[-2]]
        # The index of s in the concatenated trajectories
        for i in input_batch["traj_states"]:
            tidx.append(torch.arange(len(i) - 1) + tidx[-1][-1] + 2)
        tidx = torch.cat(tidx[1:]).to(self.device)
        return s, a, r, d, tidx, masks
    
    def train_step(self, input_batch):
        batch = self.preprocess_state(input_batch)
        s, a, _, _, tidx, _ = batch
        s = s[tidx]
        # a = F.one_hot(a.long(), num_classes=self.num_tokens).to(self.device)

        self.actor.train()
        actor_logits = self.actor(s)

        loss_a = torch.nn.functional.cross_entropy(actor_logits.view(-1, self.num_tokens), a.view(-1), ignore_index=self.num_tokens)
        self.actor_opt.zero_grad()
        loss_a.backward()
        actor_grad_norm = torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.args.gen_clip)
        self.actor_opt.step()
        self.actor.eval()

        return {"actor_loss": loss_a.item(), "actor_grad_norm": actor_grad_norm}   
    
    def forward(self, x, lens, return_all=False, coef=1, pad=2):
        if self.args.gen_model_type == "mlp":
            inp_x = F.one_hot(x, num_classes=self.num_tokens+1)[:, :, :-1].to(torch.float32)
            inp = torch.zeros(x.shape[0], self.max_len, self.num_tokens)
            inp[:, :inp_x.shape[1], :] = inp_x
            inp = inp.reshape(x.shape[0], -1).to(self.device)
            out = self.actor(inp, None, lens=lens, return_all=return_all, offline=False) * coef
            return out    
        out = self.actor(x.swapaxes(0,1), x.eq(pad), lens=lens, return_all=return_all) * coef
        return out

    def save_model(self, path):
        torch.save(self.state_dict(), path)

    def load_model(self, path):
        self.load_state_dict(torch.load(path))
        self.actor.eval()
        self.actor.to(self.device)
        
    def test_imitation(self, input_batch, ensemble=False):
        batch = self.preprocess_state(input_batch)
        s, a, _, _, tidx, _ = batch
        s = s[tidx]
        # a_expert = F.one_hot(a.long(), num_classes=self.num_tokens).to(self.device)
        logits = self.actor(s)
        accuracy = (torch.argmax(logits, dim=-1) == a).float().mean()
        print("Accuracy:", accuracy.item())
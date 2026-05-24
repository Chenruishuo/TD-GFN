import torch
import torch.nn.functional as F
import torch.nn as nn
from lib.generator.base import GeneratorBase
from lib.model.mlp import MLP

LOGINF = 1000

class Scalar(nn.Module):
    def __init__(self, init_value: float):
        super().__init__()
        self.constant = nn.Parameter(torch.tensor(init_value, dtype=torch.float32))

    def forward(self) -> nn.Parameter:
        return self.constant

class CQLGenerator(GeneratorBase):    
    def __init__(self, args, tokenizer):
        super().__init__(args)
        self.leaf_coef = args.gen_leaf_coef
        self.out_coef = args.gen_output_coef
        self.loss_eps = torch.tensor(float(args.gen_loss_eps), dtype=torch.float32).to(args.device)
        self.pad_tok = 2
        self.num_tokens = args.vocab_size
        self.max_len = args.gen_max_len
        self.balanced_loss = args.gen_balanced_loss == 1
        self.cql_alpha = getattr(args, 'cql_alpha', 1.0)  # CQL正则化系数
        self.cql_temp = getattr(args, 'cql_temp', 1.0)    # CQL温度参数
        self.debug_nans = getattr(args, 'debug_nans', True)  # 是否打印NaN调试信息
        
        if args.gen_model_type == "mlp":
            self.model = MLP(num_tokens=self.num_tokens, 
                            num_outputs=self.num_tokens, 
                            num_hid=args.gen_num_hidden,
                            num_layers=2,
                            max_len=self.max_len,
                            dropout=0,
                            partition_init=args.gen_partition_init,
                            causal=args.gen_do_explicit_Z)
        self.model.to(args.device)
        self.opt = torch.optim.Adam(self.model.parameters(), args.gen_learning_rate, weight_decay=args.gen_L2,
                            betas=(0.9, 0.999))
        self.device = args.device
        self.tokenizer = tokenizer
        self.args = args
        
        # 如果使用自动调整alpha
        self.log_alpha = Scalar(0.0)
        self.alpha_optimizer = torch.optim.Adam(
            self.log_alpha.parameters(),
            lr=getattr(args, 'tune_learning_rate', 3e-4),
        )

    @property
    def Z(self):
        return self.model.Z

    def train_step(self, input_batch):
        batch = self.preprocess_state(input_batch)
        loss, info, states_visited = self.get_loss(batch)
        if not torch.isnan(loss) and not torch.isinf(loss):
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.gen_clip)
            self.opt.step()
            self.opt.zero_grad()
        else:
            print("警告: 损失函数是NaN或Inf，跳过此批次更新")
        return loss, info, states_visited
    
    def preprocess_state(self, input_batch):
        s = self.tokenizer.process(sum(input_batch["traj_states"], [])).to(self.device)
        if self.args.gen_model_type == "mlp":
            inp_x = F.one_hot(s, num_classes=self.num_tokens+1)[:, :, :-1].to(torch.float32)
            inp = torch.zeros(s.shape[0], self.max_len, self.num_tokens, dtype=torch.float32)
            inp[:, :inp_x.shape[1], :] = inp_x
            s = inp.reshape(s.shape[0], -1).to(self.device).detach()
        a = torch.tensor(sum(input_batch["traj_actions"], []), dtype=torch.long).to(self.device)
        r = torch.tensor(sum(input_batch["traj_rewards"], []), dtype=torch.float32).to(self.device).clamp(min=0)
        d = torch.tensor(sum(input_batch["traj_dones"], []), dtype=torch.float32).to(self.device)
        masks = torch.tensor(sum(input_batch["masks"], []), dtype=torch.bool).to(self.device) if "masks" in input_batch else None
        tidx = [[-2]]
        # The index of s in the concatenated trajectories
        for i in input_batch["traj_states"]:
            tidx.append(torch.arange(len(i) - 1) + tidx[-1][-1] + 2)
        tidx = torch.cat(tidx[1:]).to(self.device)
        return s, a, r, d, tidx, masks

    def _alpha_and_alpha_loss(self, log_pi: torch.Tensor):
        alpha_loss = -(
            self.log_alpha() * (log_pi - (self.args.vocab_size)).detach()
        ).mean()
        alpha = self.log_alpha().exp() * 10
        return alpha, alpha_loss
    
    def _check_nan(self, tensor, name=""):
        if self.debug_nans and (torch.isnan(tensor).any() or torch.isinf(tensor).any()):
            print(f"警告: {name} 中存在 NaN 或 Inf 值")
            print(f"形状: {tensor.shape}")
            print(f"最小值: {tensor.min()}, 最大值: {tensor.max()}")
            return True
        return False

    def get_loss(self, batch):
        s, a, r, d, tidx, masks = batch
        r = torch.nan_to_num(r, nan=0, posinf=0, neginf=0)
        
        # 进行模型前向传播，获取Q值
        try:
            if self.args.gen_model_type == "mlp":
                if self.args.task == "tfbind":
                    Q = self.model(s, s.gt(3))
                elif self.args.task == "gfp":
                    Q = self.model(s, s.gt(19))
                else:
                    Q = self.model(s, s.gt(20))
                    
            self._check_nan(Q, "Q值")
            
            # 将Q值限制在合理范围内，避免数值不稳定
            Q = torch.clamp(Q, min=-10.0, max=10.0)
            
            # 从Q值中获取当前状态-动作对的值
            qsa = Q[tidx, a]
            self._check_nan(qsa, "qsa")
            
            # 计算下一个状态的值，使用logsumexp来稳定计算
            qsp = torch.logsumexp(Q[tidx+1], dim=1)
            qsp = qsp * (1-d) - LOGINF * d
            self._check_nan(qsp, "qsp")
            
            # 计算目标Q值，使用对数空间避免数值不稳定
            # 我们在对数空间中进行计算，避免使用exp导致的溢出
            log_target_q = torch.log(r + self.loss_eps) 
            log_next_q = qsp
            
            # 使用logaddexp进行稳定的计算
            # log(r + (1-d)*exp(qsp)) = log(r + (1-d)*target_next_q)
            log_combined = torch.logaddexp(
                torch.log(r + self.loss_eps),
                torch.log1p(-d + 1e-8) + qsp
            )
            
            target_q = torch.exp(log_combined).detach()
            self._check_nan(target_q, "target_q")
            
            # TD损失
            td_loss = F.mse_loss(qsa, target_q)
            self._check_nan(td_loss, "td_loss")
            
            # CQL损失计算 - 在对数空间中稳定操作
            # 对当前状态下的所有动作计算logsumexp
            # 除以温度系数，然后再乘回去，增加数值稳定性
            temp = torch.tensor(self.cql_temp, dtype=torch.float32).to(self.device)
            cql_q_logsum = torch.logsumexp(Q[tidx] / temp, dim=1) * temp
            self._check_nan(cql_q_logsum, "cql_q_logsum")
            
            # 数据中动作的Q值
            cql_q_data = qsa
            
            # CQL损失：降低所有动作的Q值，提高数据中动作的Q值
            cql_diff = cql_q_logsum - cql_q_data
            cql_loss = cql_diff.mean()
            self._check_nan(cql_loss, "cql_loss")
            
            # 合并损失
            cql_alpha = torch.tensor(self.cql_alpha, dtype=torch.float32).to(self.device)
            loss = td_loss + cql_alpha * cql_loss
            self._check_nan(loss, "总损失")
            
            # 如果启用了自动调整alpha
            alpha, alpha_loss = self._alpha_and_alpha_loss(cql_diff)
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward(retain_graph=True)
            self.alpha_optimizer.step()
            
            info = {
                "td_loss": td_loss,
                "cql_loss": cql_loss,
                "alpha": alpha,
                "alpha_loss": alpha_loss,
            }
            
        except Exception as e:
            print(f"计算损失时发生错误: {str(e)}")
            import traceback
            traceback.print_exc()
            
            raise e
            
        return loss, info, tidx.shape[0]

    def forward(self, x, lens, return_all=False, coef=1, pad=2):
        if self.args.gen_model_type == "mlp":
            inp_x = F.one_hot(x, num_classes=self.num_tokens+1)[:, :, :-1].to(torch.float32)
            inp = torch.zeros(x.shape[0], self.max_len, self.num_tokens, dtype=torch.float32)
            inp[:, :inp_x.shape[1], :] = inp_x
            inp = inp.reshape(x.shape[0], -1).to(self.device)
            out = self.model(inp, None, lens=lens, return_all=return_all) * self.out_coef
            return out    
        out = self.model(x.swapaxes(0,1), x.eq(pad), lens=lens, return_all=return_all) * self.out_coef
        return out
        
class IQLGenerator(GeneratorBase):    
    def __init__(self, args, tokenizer):
        super().__init__(args)
        self.leaf_coef = args.gen_leaf_coef
        self.out_coef = args.gen_output_coef
        self.loss_eps = torch.tensor(float(args.gen_loss_eps), dtype=torch.float32).to(args.device)
        self.pad_tok = 2
        self.num_tokens = args.vocab_size
        self.max_len = args.gen_max_len
        self.balanced_loss = args.gen_balanced_loss == 1
        self.debug_nans = getattr(args, 'debug_nans', True)  # 是否打印NaN调试信息
        
        # IQL特有参数
        self.expectile = getattr(args, 'iql_expectile', 0.8)  # expectile参数，默认0.7
        self.temperature = getattr(args, 'iql_temperature', 1.0)  # 温度参数
        self.advantage_weight = getattr(args, 'iql_advantage_weight', 1.0)  # 优势函数权重
        
        # 创建Q函数、V函数和策略网络
        if args.gen_model_type == "mlp":
            # Q网络 - 状态-动作值函数
            self.q_model = MLP(num_tokens=self.num_tokens, 
                            num_outputs=self.num_tokens, 
                            num_hid=args.gen_num_hidden,
                            num_layers=2,
                            max_len=self.max_len,
                            dropout=0,
                            partition_init=args.gen_partition_init,
                            causal=args.gen_do_explicit_Z)
            
            # V网络 - 状态值函数
            self.v_model = MLP(num_tokens=self.num_tokens, 
                            num_outputs=1,  # V函数只输出一个标量值
                            num_hid=args.gen_num_hidden,
                            num_layers=2,
                            max_len=self.max_len,
                            dropout=0,
                            partition_init=False,
                            causal=False)
            
        self.q_model.to(args.device)
        self.v_model.to(args.device)
        
        # 优化器
        self.q_opt = torch.optim.Adam(self.q_model.parameters(), args.gen_learning_rate, 
                                    weight_decay=args.gen_L2, betas=(0.9, 0.999))
        self.v_opt = torch.optim.Adam(self.v_model.parameters(), args.gen_learning_rate, 
                                    weight_decay=args.gen_L2, betas=(0.9, 0.999))
        
        self.device = args.device
        self.tokenizer = tokenizer
        self.args = args
        
        # 自动调整温度系数
        self.log_alpha = Scalar(0.0)
        self.alpha_optimizer = torch.optim.Adam(
            self.log_alpha.parameters(),
            lr=getattr(args, 'tune_learning_rate', 3e-4),
        )

    @property
    def Z(self):
        return self.q_model.Z

    def train_step(self, input_batch):
        batch = self.preprocess_state(input_batch)
        loss, info, states_visited = self.get_loss(batch)
        if not torch.isnan(loss) and not torch.isinf(loss):
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.q_model.parameters(), self.args.gen_clip)
            torch.nn.utils.clip_grad_norm_(self.v_model.parameters(), self.args.gen_clip)
            self.q_opt.step()
            self.v_opt.step()
            self.q_opt.zero_grad()
            self.v_opt.zero_grad()
        else:
            print("警告: 损失函数是NaN或Inf，跳过此批次更新")
        return loss, info, states_visited
    
    def preprocess_state(self, input_batch):
        s = self.tokenizer.process(sum(input_batch["traj_states"], [])).to(self.device)
        if self.args.gen_model_type == "mlp":
            inp_x = F.one_hot(s, num_classes=self.num_tokens+1)[:, :, :-1].to(torch.float32)
            inp = torch.zeros(s.shape[0], self.max_len, self.num_tokens, dtype=torch.float32)
            inp[:, :inp_x.shape[1], :] = inp_x
            s = inp.reshape(s.shape[0], -1).to(self.device).detach()
        a = torch.tensor(sum(input_batch["traj_actions"], []), dtype=torch.long).to(self.device)
        r = torch.tensor(sum(input_batch["traj_rewards"], []), dtype=torch.float32).to(self.device).clamp(min=0)
        d = torch.tensor(sum(input_batch["traj_dones"], []), dtype=torch.float32).to(self.device)
        masks = torch.tensor(sum(input_batch["masks"], []), dtype=torch.bool).to(self.device) if "masks" in input_batch else None
        tidx = [[-2]]
        # The index of s in the concatenated trajectories
        for i in input_batch["traj_states"]:
            tidx.append(torch.arange(len(i) - 1) + tidx[-1][-1] + 2)
        tidx = torch.cat(tidx[1:]).to(self.device)
        return s, a, r, d, tidx, masks

    def _alpha_and_alpha_loss(self, log_pi: torch.Tensor):
        alpha_loss = -(
            self.log_alpha() * (log_pi - (self.args.vocab_size)).detach()
        ).mean()
        alpha = self.log_alpha().exp() * 10
        return alpha, alpha_loss
    
    def _check_nan(self, tensor, name=""):
        if self.debug_nans and (torch.isnan(tensor).any() or torch.isinf(tensor).any()):
            print(f"警告: {name} 中存在 NaN 或 Inf 值")
            print(f"形状: {tensor.shape}")
            print(f"最小值: {tensor.min()}, 最大值: {tensor.max()}")
            return True
        return False
    
    def _expectile_loss(self, diff, expectile=0.7):
        """计算Expectile损失"""
        weight = torch.where(diff > 0, expectile, (1 - expectile))
        return weight * (diff ** 2)

    def get_loss(self, batch):
        s, a, r, d, tidx, masks = batch
        r = torch.nan_to_num(r, nan=0, posinf=0, neginf=0)
        
        try:
            # 1. 计算Q值和V值
            if self.args.gen_model_type == "mlp":
                if self.args.task == "tfbind":
                    Q = self.q_model(s, s.gt(3))
                    v = self.v_model(s, s.gt(3))
                elif self.args.task == "gfp":
                    Q = self.q_model(s, s.gt(19))
                    v = self.v_model(s, s.gt(19))
                else:
                    Q = self.q_model(s, s.gt(20))
                    v = self.v_model(s, s.gt(20))
            
            # 将值限制在合理范围内，避免数值不稳定
            Q = torch.clamp(Q, min=-10.0, max=10.0)
            v = torch.clamp(v, min=-10.0, max=10.0).squeeze(-1)  # 去掉最后一个维度
            
            self._check_nan(Q, "Q值")
            self._check_nan(v, "V值")
            
            # 获取当前状态-动作对的Q值
            qsa = Q[tidx, a]
            v_s = v[tidx]  # 当前状态的V值
            v_sp = v[tidx+1]  # 下一状态的V值
            v_sp = v_sp * (1-d) - LOGINF * d  # 终止状态的V值设为很小的负数
            
            self._check_nan(qsa, "qsa")
            self._check_nan(v_s, "v_s")
            self._check_nan(v_sp, "v_sp")
            
            # 2. 计算目标Q值 (r + γV(s'))
            target_q = r + (1-d) * v_sp.detach()
            self._check_nan(target_q, "target_q")
            
            # 3. 更新Q函数 - 标准TD损失
            q_loss = F.mse_loss(qsa, target_q.detach())
            
            # 4. 计算Expectile损失来更新V函数
            # V(s)应该接近Q(s,a)的expectile
            v_target = qsa.detach()  # 使用Q(s,a)作为V(s)的目标
            v_diff = v_target - v_s
            expectile_loss = self._expectile_loss(v_diff, self.expectile).mean()
            
            # 5. 计算优势函数 A(s,a) = Q(s,a) - V(s)
            advantage = (qsa - v_s.detach())
            self._check_nan(advantage, "advantage")
            
            # 使用softmax策略计算策略损失
            # 对优势函数进行缩放以控制贪婪程度
            scaled_advantage = advantage / self.temperature
            
            # 6. 计算总损失
            loss = q_loss + expectile_loss
            
            # 记录信息
            info = {
                "q_loss": q_loss,
                "expectile_loss": expectile_loss,
                "advantage_mean": advantage.mean(),
                "v_mean": v_s.mean(),
                "q_mean": qsa.mean(),
            }
            
        except Exception as e:
            print(f"计算损失时发生错误: {str(e)}")
            import traceback
            traceback.print_exc()
            raise e
            
        return loss, info, tidx.shape[0]

    def forward(self, x, lens, return_all=False, coef=1, pad=2):
        """前向传播，用于生成序列"""
        if self.args.gen_model_type == "mlp":
            inp_x = F.one_hot(x, num_classes=self.num_tokens+1)[:, :, :-1].to(torch.float32)
            inp = torch.zeros(x.shape[0], self.max_len, self.num_tokens, dtype=torch.float32)
            inp[:, :inp_x.shape[1], :] = inp_x
            inp = inp.reshape(x.shape[0], -1).to(self.device)
            
            # 使用Q函数评分
            out = self.q_model(inp, None, lens=lens, return_all=return_all) * self.out_coef
            return out
        
        out = self.q_model(x.swapaxes(0,1), x.eq(pad), lens=lens, return_all=return_all) * self.out_coef
        return out

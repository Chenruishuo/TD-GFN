from lib.oracle_wrapper import get_oracle
import torch
import numpy as np
import argparse
import pickle
from tqdm import tqdm

parser = argparse.ArgumentParser()

parser.add_argument("--method", default='cfn')
parser.add_argument("--cuda", default=0, type=int)
parser.add_argument("--load_scores_path", default='offline_dataset')

# Multi-round
parser.add_argument("--num_rounds", default=1, type=int)
parser.add_argument("--task", default="amp", type=str)
parser.add_argument("--num_sampled_per_round", default=256*4, type=int) # 10k
parser.add_argument("--num_folds", default=5)
parser.add_argument("--vocab_size", default=21)
parser.add_argument("--max_len", default=65)
parser.add_argument("--gen_max_len", default=50+1)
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
parser.add_argument("--gen_learning_rate", default=5e-5, type=float)
parser.add_argument("--gen_Z_learning_rate", default=5e-3, type=float)
parser.add_argument("--gen_clip", default=10, type=float)
parser.add_argument("--gen_num_iterations", default=100000, type=int) # Maybe this is too low?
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
parser.add_argument("--gen_data_sample_per_step", default=0, type=int)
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
parser.add_argument("--offline_data_path", default='offline_dataset/offline_data.pkl', type=str)
# parser.add_argument("--offline_data_sample_per_step", default=32, type=int)
parser.add_argument("--offline_data_sample_per_step", default=16, type=int)
parser.add_argument("--offline_metric_path", default='mask_metric.pkl', type=str)
parser.add_argument("--tune_learning_rate", default=2e-5, type=float)

# GAIL
parser.add_argument("--gail_epochs", default=8000, type=int)
parser.add_argument("--save_gail_path", default='offline_dataset/gail')
parser.add_argument("--record_gail", action="store_true")
parser.add_argument("--ensemble_steps", default=2000, type=int)
parser.add_argument("--ensemble", default=True, type=lambda x: (str(x).lower() == 'true'))
parser.add_argument("--sigma_coef", default=2, type=float)

args = parser.parse_args()
torch.manual_seed(args.seed)
np.random.seed(args.seed)
args.device = torch.device(f'cuda:{args.cuda}' if args.cuda>=0 else 'cpu')
oracle = get_oracle(args)

data = pickle.load(open("offline_dataset/offline_data_final.pkl", "rb"))
samples, labels = data
new_lables = []
for i in tqdm(range(len(samples))):
    new_lables.append(oracle(samples[i]))
pickle.dump((samples, new_lables), open("offline_dataset/offline_data.pkl", "wb"))
import pickle
from offline_mols import Proxy
import torch
import argparse
import time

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
parser.add_argument("--print_array_length", default=False, action='store_true')
parser.add_argument("--progress", default='yes')
parser.add_argument("--floatX", default='float64')
parser.add_argument("--include_nblocks", default=False)
parser.add_argument("--balanced_loss", default=True)
parser.add_argument("--do_wrong_thing", default=False)
parser.add_argument("--data_size", default=10000, type=int)
parser.add_argument("--debug", default=False, action='store_true')
parser.add_argument("--alpha_1", default=0.01, type=float)
parser.add_argument("--alpha_multiplier", default=10.0, type=float)
parser.add_argument("--use_automatic_entropy_tuning", default=1, type=float)
parser.add_argument("--tune_learning_rate", default=2e-5, type=float)
parser.add_argument("--seed", default=1, type=int)

parser.add_argument("--obj", default='qm', type=str)
parser.add_argument("--N", default=16, type=int)
parser.add_argument("--quantile_dim", default=256, type=int)
parser.add_argument("--nvec", default=256, type=int)
parser.add_argument("--ts", default=False, action='store_true')
parser.add_argument("--quick_run", default=False, action='store_true')
parser.add_argument("--load_data", default=False, action='store_true')
parser.add_argument("--mask_path",  default='mask_data/forward_mask', type=str)
parser.add_argument("--size",  default=200000, type=int)
parser.add_argument("--entropy_coeff", default=1.0, type=float)

# GAIL
parser.add_argument("--gail_epochs", default=1000, type=int)
parser.add_argument("--gail_path", default='models/dac/')
parser.add_argument("--record_gail", default=False, action='store_true')
parser.add_argument("--sigma_coef", default=1.0, type=float)

args = parser.parse_args()

bpath = "data/blocks_PDB_105.json"

device = torch.device(f'cuda:{args.cuda}')

if args.floatX == 'float32':
    args.floatX = torch.float
else:
    args.floatX = torch.double

proxy = Proxy(args, bpath, device)

data = pickle.load(open("data/offline-proxy.pkl", "rb"))

for i in range(len(data)):
    if data[i][4]:
        # print(i)
        # item = list(data[i])
        # item[2] = (proxy(data[i][3])/args.reward_norm)**args.reward_exp
        # data[i] = tuple(item)
        print(data[i][2])
        print((proxy(data[i][3])/args.reward_norm)**args.reward_exp)
        time.sleep(2)

# pickle.dump(data, open("data/offline-proxy.pkl", "wb"))
print("done")

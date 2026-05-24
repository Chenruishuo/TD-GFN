cd "$(dirname "$0")"
source activate mols
python offline_mols.py --obj=gail_imitation --gail_reward_coef=0.0 --cuda=0 --seed=0 &
python offline_mols.py --obj=bc_imitation --gail_reward_coef=0.0 --cuda=1 --seed=0 &
wait
python offline_mols.py --obj=gail_imitation --gail_reward_coef=0.0 --cuda=0 --seed=2 &
python offline_mols.py --obj=bc_imitation --gail_reward_coef=0.0 --cuda=1 --seed=2 &
wait

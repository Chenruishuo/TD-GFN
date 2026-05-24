cd "$(dirname "$0")"
source activate mols
python offline_mols.py --obj=dac-qm --gail_reward_coef=1.0 --cuda=0 --seed=0 &
wait
python offline_mols.py --obj=dac-qm --gail_reward_coef=1.0 --cuda=0 --seed=2 &
wait

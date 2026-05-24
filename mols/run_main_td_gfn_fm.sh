cd "$(dirname "$0")"
source activate mols
python baselines.py --obj=cql --cuda=0 --seed=0 &
python baselines.py --obj=iql --cuda=1 --seed=0 &
python offline_mols.py --obj=dac-fm --gail_reward_coef=1.0 --cuda=2 --seed=0 &
wait
python baselines.py --obj=cql --cuda=0 --seed=2 &
python baselines.py --obj=iql --cuda=1 --seed=2 &
python offline_mols.py --obj=dac-fm --gail_reward_coef=1.0 --cuda=2 --seed=2 &
wait

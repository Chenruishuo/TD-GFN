cd "$(dirname "$0")"
source activate mols
python offline_mols.py --obj=online-origin --cuda=1 --seed=1 --num_iterations=4000 &
python offline_mols.py --obj=online-origin --cuda=0 --seed=2 --num_iterations=4000 &
wait

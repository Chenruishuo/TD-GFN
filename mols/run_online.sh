cd "$(dirname "$0")"
source activate mols
python offline_mols.py --obj=online --cuda=0 --seed=0 &
wait
python offline_mols.py --obj=online --cuda=0 --seed=2 &
wait

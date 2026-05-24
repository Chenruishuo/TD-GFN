cd "$(dirname "$0")"
source activate mols
python offline_mols.py --obj=fm --cuda=0 --seed=0 &
python offline_mols.py --obj=fm-wo --cuda=1 --seed=0 &
wait
python offline_mols.py --obj=fm --cuda=0 --seed=2 &
python offline_mols.py --obj=fm-wo --cuda=1 --seed=2 &
wait

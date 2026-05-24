for seed in 0 1 2
do
    python -u morec_gfn.py --dataType=random.pt --seed=$seed &
    python -u morec_gfn.py --dataType=mixed.pt --seed=$seed &
    python -u morec_gfn.py --dataType=expert.pt --seed=$seed &
done
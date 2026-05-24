for seed in 0 1 2
do
    python -u bimorec_gfn.py --dataType=random.pt --seed=$seed &
    python -u bimorec_gfn.py --dataType=mixed.pt --seed=$seed &
    python -u bimorec_gfn.py --dataType=expert.pt --seed=$seed &
done
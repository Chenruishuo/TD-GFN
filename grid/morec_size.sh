for seed in 0 1 2
do
    python -u morec_gfn.py --dataType=expert.pt --seed=$seed --replay_size=400 &
    python -u morec_gfn.py --dataType=expert.pt --seed=$seed --replay_size=2000 &
done

for seed in 0 1 2
do
    python -u masked_gfn.py --dataType=expert.pt --seed=$seed --replay_size=400 &
    python -u masked_gfn.py --dataType=expert.pt --seed=$seed --replay_size=2000 &
done
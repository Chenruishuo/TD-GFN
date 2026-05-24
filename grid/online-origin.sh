for seed in 0 1 2
do
    python -u online-origin.py --dataType=expert.pt --seed=$seed --replay_size=0 &
done
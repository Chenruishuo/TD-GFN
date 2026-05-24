for seed in 0 1 2
do
    python -u online.py --dataType=random.pt --seed=$seed &
    python -u online.py --dataType=mixed.pt --seed=$seed &
    python -u online.py --dataType=expert.pt --seed=$seed &
done
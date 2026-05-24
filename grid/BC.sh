for replay_size in 20000
do
    for seed in 0 1 2
    do
        python -u BC.py --dataType=bad.pt --seed=$seed --replay_size=$replay_size &
        python -u BC.py --dataType=median.pt --seed=$seed --replay_size=$replay_size &
        python -u BC.py --dataType=mixed.pt --seed=$seed --replay_size=$replay_size &
        python -u BC.py --dataType=expert.pt --seed=$seed --replay_size=$replay_size &
    done
done
wait

for replay_size in 2000 400
do
    for seed in 0 1 2
    do
        python -u BC.py --dataType=median.pt --seed=$seed --replay_size=$replay_size &
        python -u BC.py --dataType=mixed.pt --seed=$seed --replay_size=$replay_size &
        python -u BC.py --dataType=expert.pt --seed=$seed --replay_size=$replay_size &
    done
done

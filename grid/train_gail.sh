for replay_size in 400 2000 20000
do
    for seed in 0 1 2
    do
        python -u morec_gfn.py --dataType=random.pt --seed=$seed --replay_size=$replay_size --record_gail=True &
        python -u morec_gfn.py --dataType=mixed.pt --seed=$seed --replay_size=$replay_size --record_gail=True --gail_epochs=3000 &
        python -u morec_gfn.py --dataType=expert.pt --seed=$seed --replay_size=$replay_size --record_gail=True &
    done
done
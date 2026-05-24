for replay_size in 400 2000
do
    for seed in 0 1 2
    do
        python -u dac_gfn.py --dataType=mixed.pt --seed=$seed --replay_size=$replay_size --gail_epochs 2000 --sigma_coef 2 &
        python -u dac_gfn.py --dataType=expert.pt --seed=$seed --replay_size=$replay_size --gail_epochs 5000 --sigma_coef 7 &
    done
done

for replay_size in 20000
do
    for seed in 0 1 2
    do
        python -u dac_gfn.py --dataType=mixed.pt --seed=$seed --replay_size=$replay_size --gail_epochs 2000 --sigma_coef 3 &
        python -u dac_gfn.py --dataType=expert.pt --seed=$seed --replay_size=$replay_size --gail_epochs 5000 --sigma_coef 7 &
    done
done
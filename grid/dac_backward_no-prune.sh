for seed in 0 1 2
do
    python -u dac_backward_no-prune.py --dataType=expert.pt --seed=$seed --replay_size=20000 --gail_epochs 5000 --sigma_coef 7 --correct_coef 1 &
    python -u dac_backward_no-prune.py --dataType=mixed.pt --seed=$seed --replay_size=20000 --gail_epochs 5000 --sigma_coef 7 --correct_coef 1 &
    python -u dac_backward_no-prune.py --dataType=median.pt --seed=$seed --replay_size=20000 --gail_epochs 5000 --sigma_coef 3 --correct_coef 1 &
    python -u dac_backward_no-prune.py --dataType=random.pt --seed=$seed --replay_size=20000 --gail_epochs 5000 --sigma_coef 7 --correct_coef 1 &
done
wait

for seed in 0 1 2
do
    python -u dac_backward_no-prune.py --dataType=expert.pt --seed=$seed --replay_size=2000 --gail_epochs 5000 --sigma_coef 7 --correct_coef 1 &
    python -u dac_backward_no-prune.py --dataType=mixed.pt --seed=$seed --replay_size=2000 --gail_epochs 5000 --sigma_coef 7 --correct_coef 1 &
    python -u dac_backward_no-prune.py --dataType=median.pt --seed=$seed --replay_size=2000 --gail_epochs 5000 --sigma_coef 7 --correct_coef 1 &
done

for seed in 0 1 2
do  
    python -u dac_backward_no-prune.py --dataType=expert.pt --seed=$seed --replay_size=400 --gail_epochs 5000 --sigma_coef 7 --correct_coef 1 &
    python -u dac_backward_no-prune.py --dataType=mixed.pt --seed=$seed --replay_size=400 --gail_epochs 5000 --sigma_coef 7 --correct_coef 1 &
    python -u dac_backward_no-prune.py --dataType=median.pt --seed=$seed --replay_size=400 --gail_epochs 5000 --sigma_coef 7 --correct_coef 1 &
done


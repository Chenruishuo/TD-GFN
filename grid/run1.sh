# for seed in 0 1 2
# do
#     python -u dac_backward.py --dataType=median_20^4.pt --seed=$seed --replay_size=20000 --horizon 20 &
#     python -u conservative.py --dataType=median_20^4.pt --seed=$seed --replay_size=20000 --horizon 20 &
# done

for seed in 0 1 2
do
    python -u dac_backward_tb_fix.py --dataType=expert.pt --seed=$seed --replay_size=2000 --gail_epochs 5000 --sigma_coef 7 --correct_coef 1 &
    python -u dac_backward_tb_fix.py --dataType=mixed.pt --seed=$seed --replay_size=2000 --gail_epochs 5000 --sigma_coef 7 --correct_coef 1 &
done


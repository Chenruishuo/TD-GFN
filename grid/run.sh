# for seed in 0 1 2
# do
#     python -u dac_backward_tb_fix.py --dataType=expert.pt --seed=$seed --replay_size=20000 --gail_epochs 5000 --sigma_coef 7 --correct_coef 1 &
#     python -u dac_backward_tb_fix.py --dataType=mixed.pt --seed=$seed --replay_size=20000 --gail_epochs 5000 --sigma_coef 7 --correct_coef 1 &
#     python -u dac_backward_tb_fix.py --dataType=bad.pt --seed=$seed --replay_size=20000 --gail_epochs 5000 --sigma_coef 7 --correct_coef 1 &
#     python -u dac_backward_tb_fix.py --dataType=median.pt --seed=$seed --replay_size=20000 --gail_epochs 5000 --sigma_coef 3 --correct_coef 1 &
# done
# wait
# for seed in 0 1 2
# do
#     python -u dac_backward_tb.py --dataType=expert.pt --seed=$seed --replay_size=20000 --gail_epochs 5000 --sigma_coef 7 --correct_coef 1 &
#     python -u dac_backward_tb.py --dataType=mixed.pt --seed=$seed --replay_size=20000 --gail_epochs 5000 --sigma_coef 7 --correct_coef 1 &
#     python -u dac_backward_tb.py --dataType=bad.pt --seed=$seed --replay_size=20000 --gail_epochs 5000 --sigma_coef 7 --correct_coef 1 &
#     python -u dac_backward_tb.py --dataType=median.pt --seed=$seed --replay_size=20000 --gail_epochs 5000 --sigma_coef 3 --correct_coef 1 &
# done

# for seed in 0 1 2
# do
#     python -u dac_backward.py --dataType=expert_20^4.pt --seed=$seed --replay_size=20000 --horizon 20 --gail_epochs 5000 --sigma_coef 3 --correct_coef 1 &
#     # python -u dac_backward.py --dataType=mixed_20^4.pt --seed=$seed --replay_size=20000 --horizon 20 --gail_epochs 5000 --sigma_coef 3 --correct_coef 1 &
#     # python -u dac_backward.py --dataType=bad_20^4.pt --seed=$seed --replay_size=20000 --horizon 20 --gail_epochs 5000 --sigma_coef 3 --correct_coef 1 &
# done

python -u generateData.py --horizon=20 --data_name=median_20^4.pt --n_train_steps=10000 &
wait
python -u evaluate_dataset.py median_20^4.pt --horizon=20 &
wait
for seed in 0 1 2
do
    python -u dac_backward.py --dataType=median_20^4.pt --seed=$seed --replay_size=20000 --sigma_coef 3 --horizon 20 &
    # python -u dac_backward.py --dataType=median_20^4.pt --seed=$seed --replay_size=20000 --sigma_coef 5 --horizon 20 &
    # python -u dac_backward.py --dataType=median_20^4.pt --seed=$seed --replay_size=20000 --sigma_coef 7 --horizon 20 &
    python -u conservative.py --dataType=median_20^4.pt --seed=$seed --replay_size=20000 --horizon 20 &
done

# for seed in 0 1 2
# do
#     # python -u conservative.py --dataType=expert_20^4.pt --seed=$seed --replay_size=20000 --horizon 20 &
#     # python -u conservative.py --dataType=mixed_20^4.pt --seed=$seed --replay_size=20000 --horizon 20 &
#     python -u conservative.py --dataType=bad_20^4.pt --seed=$seed --replay_size=20000 --horizon 20 &
# done

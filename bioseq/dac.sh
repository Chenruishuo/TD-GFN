for seed in 0 1 2
do
    python -u offline_amp.py --method=dac --seed=$seed --cuda=$((seed+1)) --sigma_coef=2 --gail_epochs=1000 &
done
# wait

# for seed in 0 1 2
# do
#     python -u offline_amp.py --method=dac --seed=$seed --cuda=$((seed+1)) --sigma_coef=1 &
# done
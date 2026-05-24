for seed in 0 1 2
do
    python -u offline_amp.py --method=conservative_dac --seed=$seed --cuda=$((seed+1)) --sigma_coef=0 --gail_epochs=1000 &
done
wait

for seed in 0 1 2
do
    python -u offline_amp.py --method=conservative_dac --seed=$seed --cuda=$((seed+1)) --sigma_coef=-1 --gail_epochs=1000 &
done
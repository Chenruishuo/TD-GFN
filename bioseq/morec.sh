for seed in 0 1 2
do
    python -u offline_amp.py --method=morec --seed=$seed --cuda=$((seed+1)) --sigma_coef=2 &
done
wait

for seed in 0 1 2
do
    python -u offline_amp.py --method=morec --seed=$seed --cuda=$((seed+1)) --sigma_coef=1 &
done
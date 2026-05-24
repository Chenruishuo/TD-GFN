for seed in 0 1 2
do
    python -u offline_amp.py --method=bc_imitation --seed=$seed --cuda=$((seed+1))&
done
wait

for seed in 0 1 2
do
    python -u offline_amp.py --method=dac_imitation --seed=$seed --correct_coef=1 --cuda=$((seed+1))&
done
wait

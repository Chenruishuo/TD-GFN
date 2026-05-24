for seed in 0 1 2
do
    python -u offline_amp.py --method=conservative_morec --seed=$seed --cuda=$((seed+1)) --sigma_coef=0 &
done
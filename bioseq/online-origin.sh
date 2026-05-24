for seed in 0 1 2
do
    python -u offline_amp.py --method=online-origin --seed=$seed --cuda=$((seed+1)) &
done
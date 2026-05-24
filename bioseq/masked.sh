for seed in 0 1 2
do
    python -u offline_amp.py --seed $seed --cuda $((seed+1)) --method masked &
done

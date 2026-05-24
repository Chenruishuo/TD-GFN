for seed in 0 1 2
do
    python -u offline_amp.py --method=cql --seed=$seed --cuda=$((seed+1)) &
done
wait

for seed in 0 1 2
do
    python -u offline_amp.py --method=iql --seed=$seed --cuda=$((seed+1)) &
done
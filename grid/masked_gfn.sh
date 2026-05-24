for mk in edge node
do
    for seed in 0 1 2
    do
        python -u masked_gfn.py --dataType=random.pt --seed=$seed --mask_type=$mk &
        python -u masked_gfn.py --dataType=mixed.pt --seed=$seed --mask_type=$mk &
        python -u masked_gfn.py --dataType=expert.pt --seed=$seed --mask_type=$mk &
    done
done
for method in cfn gfn
do
    for seed in 0 1 2
    do
        python -u conservative.py --dataType=random.pt --seed=$seed --method=$method &
        python -u conservative.py --dataType=mixed.pt --seed=$seed --method=$method &
        python -u conservative.py --dataType=expert.pt --seed=$seed --method=$method &
    done
done

# for seed in 0 1 2
# do
#     python -u conservative.py --dataType=random.pt --seed=$seed --method=cfn --mask_type=node &
#     python -u conservative.py --dataType=mixed.pt --seed=$seed --method=cfn --mask_type=node &
#     python -u conservative.py --dataType=expert.pt --seed=$seed --method=cfn  --mask_type=node &
# done

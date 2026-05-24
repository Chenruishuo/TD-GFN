for method in cfn gfn
do
    for seed in 0 1 2
    do
        # python -u conservative.py --dataType=random.pt --seed=$seed --method=$method --replay_size=200 &
        # python -u conservative.py --dataType=mixed.pt --seed=$seed --method=$method --replay_size=200 &
        python -u conservative.py --dataType=expert.pt --seed=$seed --method=$method --replay_size=400 &
    done
done

# for method in cfn gfn
# do
#     for seed in 0 1 2
#     do
#         # python -u conservative.py --dataType=random.pt --seed=$seed --method=$method --replay_size=2000 &
#         # python -u conservative.py --dataType=mixed.pt --seed=$seed --method=$method --replay_size=2000 &
#         python -u conservative.py --dataType=expert.pt --seed=$seed --method=$method --replay_size=2000 &
#     done
# done


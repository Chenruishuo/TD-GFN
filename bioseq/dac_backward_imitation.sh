for sigma_coef in 2
do
    for gail_epochs in 1000
    do
        for seed in 0 1 2
        do
            python -u offline_amp.py --method=dac_backward_imitation --correct_coef=1 --seed=$seed --cuda=$((seed+1)) --sigma_coef=$sigma_coef --gail_epochs=$gail_epochs & #--gen_num_iterations=8000 &
        done
        wait
    done
done
for seed in 0 1 2
do
    python -u morec_backward.py --seed=$seed --correct_coef=0 --sigma_coef=3 --gail_epochs=2000 --n_train_steps=100000 &
    python -u morec_backward.py --seed=$seed --correct_coef=0.5 --sigma_coef=3 --gail_epochs=2000 --n_train_steps=100000 &
    python -u morec_backward.py --seed=$seed --correct_coef=1 --sigma_coef=3 --gail_epochs=2000 --n_train_steps=100000 &
done

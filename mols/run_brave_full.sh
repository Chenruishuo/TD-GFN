#!/bin/bash

# BraVE完整实现测试脚本
# 包括action branch、深度惩罚和BC penalty
# 注意：完整版本计算量较大，训练速度会较慢

CUDA_VISIBLE_DEVICES=0 python offline_mols.py \
    --obj brave \
    --cuda 0 \
    --seed 0 \
    --bootstrap_tau 1.0 \
    --brave_gamma 0.9 \
    --brave_delta 1.0 \
    --brave_q_loss_multiplier 10.0 \
    --brave_q_weight 0.5 \
    --brave_target_network_frequency 50 \
    --brave_use_full_bve \
    --brave_use_bc_penalty


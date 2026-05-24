#!/bin/bash

# BraVE算法测试脚本（简化版本，不包含action branch和BC penalty）
# 参数对齐：
# - 环境参数使用offline_mols.py的默认值
# - BraVE参数对齐原始BraVE代码 (agents/BraVE.py)
# 
# 注意：这是简化版本，如需完整BraVE实现（包括action branch和BC penalty），
#       请使用 run_brave_full.sh

CUDA_VISIBLE_DEVICES=0 python offline_mols.py \
    --obj brave \
    --cuda 0 \
    --seed 0 \
    --bootstrap_tau 1.0 \
    --brave_gamma 0.9 \
    --brave_delta 1.0 \
    --brave_q_loss_multiplier 10.0 \
    --brave_q_weight 0.5 \
    --brave_target_network_frequency 50


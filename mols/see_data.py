pkl_data_path = "data/offline-10000-proxy.pkl"

import pickle

rewards = []
with open(pkl_data_path, 'rb') as f:
    data = pickle.load(f)
    print(len(data))

    for i in range(len(data)):
        if data[i][2] != 0:
            rewards.append(data[i][2])
        # to txt
        with open('data/offline-10000-proxy.txt', 'a') as f:
            f.write(data[i][0].smiles + ' ' + str(data[i][1]) + ' ' + str(data[i][2]) +
                    ' ' + str(data[i][3].smiles) + ' ' + str(data[i][4]) + '\n')
import numpy as np
import matplotlib.pyplot as plt

# 将rewards分成100个区间
rewards = np.array(rewards)
min_reward = np.min(rewards)
max_reward = np.max(rewards)
bins = np.linspace(min_reward, max_reward, 101)

# 计算每个区间的平均值和概率
hist, bin_edges = np.histogram(rewards, bins=bins, density=True)
bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

# 计算每个区间的平均值
avg_rewards = []
for i in range(len(bin_edges) - 1):
    mask = (rewards >= bin_edges[i]) & (rewards < bin_edges[i+1])
    if np.sum(mask) > 0:
        avg_rewards.append(np.mean(rewards[mask]))
    else:
        avg_rewards.append(bin_centers[i])

# 过滤掉概率为0的区间
valid_indices = hist > 0
log_r = np.log(np.array(avg_rewards)[valid_indices])
log_p = np.log(hist[valid_indices])

# 绘制散点图
plt.figure(figsize=(10, 6))
plt.scatter(log_r, log_p, alpha=0.7)
plt.xlabel('log(r)')
plt.ylabel('log(p)')
plt.title('Log(p) vs Log(r)')
plt.grid(True, alpha=0.3)
plt.savefig('data/log_p_vs_log_r.png')

print(f"最小奖励值: {min_reward}, 最大奖励值: {max_reward}")
print(f"有效区间数量: {np.sum(valid_indices)}")

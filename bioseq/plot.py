import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# 设置画图风格
sns.set(style="white")
plt.rcParams.update({'font.size': 20})
plt.rcParams.update({'xtick.labelsize': 20})
plt.rcParams.update({'ytick.labelsize': 18})
plt.rcParams.update({'axes.labelsize': 20})

# 方法和指标
methods = ['Proxy-GFN', 'Dataset-GFN', 'TD-GFN']
reward = [0.883, 0.895, 0.904]
reward_err = [0.001, 0.005, 0.004]
reward_dataset = 0.89639

diversity = [19.806, 25.305, 27.042]
diversity_err = [0.191, 2.624, 0.128]

convergence = [40.31, 28.80, 13.44]
convergence_err = [0.0, 0.0, 0.0]  # 无误差数据时设置为0
convergence = [x * 1e4 for x in convergence]

# 设置图的整体大小
fig, axes = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={'wspace': 0.1})

# 设置统一颜色
colors = sns.color_palette("Set2")

# 图 1: Reward-100 (Higher is better)
bars = axes[0].bar(methods, reward, yerr=reward_err, capsize=5, color=colors)
# 用一个横的虚线表示数据集的平均值
axes[0].axhline(y=reward_dataset, color='red', linestyle='--', label='Dataset')
# 用一个箭头指向这个虚线
axes[0].annotate('Dataset',
                 xy=(0.5, reward_dataset), xytext=(0.08, reward_dataset + 0.006),
                 arrowprops=dict(arrowstyle='->', lw=3, color='black'))
axes[0].set_title("Top-100 Reward (↑)", fontsize=20)
axes[0].set_ylim(0.87, 0.91)
axes[0].tick_params(axis='both', which='major', labelsize=20)

# 对特定标签加粗
for i, label in enumerate(axes[0].get_xticklabels()):
    if label.get_text() == 'TD-GFN':
        label.set_fontweight('bold')

# # 添加箭头
# axes[0].annotate('↑ better',
#                  xy=(2, 0.903), xytext=(2.1, 0.88),
#                  arrowprops=dict(arrowstyle='->', lw=1.5),
#                  fontsize=10)

# # 图 2: Diversity-100 (Higher is better)
# axes[1].bar(methods, diversity, yerr=diversity_err, capsize=5, color=colors)
# axes[1].set_title("Diversity-100 (↑)")
# axes[1].set_ylim(15, 30)

# axes[1].annotate('↑ better',
#                  xy=(2, 27), xytext=(2.1, 16),
#                  arrowprops=dict(arrowstyle='->', lw=1.5),
#                  fontsize=10)

# 图 3: Convergence Samples (Lower is better)
bars = axes[1].bar(methods, convergence, capsize=5, color=colors)
axes[1].set_title("Convergence Samples (↓)", fontsize=20)
axes[1].set_ylim(0, 45e4)
axes[1].ticklabel_format(axis='y', style='sci', scilimits=(0,0))
axes[1].tick_params(axis='both', which='major', labelsize=20)

# 对特定标签加粗
for i, label in enumerate(axes[1].get_xticklabels()):
    if label.get_text() == 'TD-GFN':
        label.set_fontweight('bold')

# axes[1].annotate('↓ better',
#                  xy=(2, 13.44e4), xytext=(2.1, 37e4),
#                  arrowprops=dict(arrowstyle='->', lw=1.5),
#                  fontsize=10)

# # 设置 y 轴标签（可选）
# for ax in axes:
#     ax.set_ylabel("Value")

# 保存图片（可选）
plt.savefig("pictures/tdgfn_comparison.pdf", bbox_inches='tight', dpi=300)

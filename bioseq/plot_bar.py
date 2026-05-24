reward = {"CQL": [0.571936667,0.218871912],
          "IQL": [0.716503333,0.197253381],
          "BC": [0.7065,0.117672845],
          "rebalanced GAIL": [0.836453333,0.044416961],
          "Dataset-GFN":[0.787836667,0.046917648],
          "Proxy-GFN": [0.868,0.015],
          "COFlowNet":[0.904083333,0.010432949],
          "TD-GFN (Ours)":[0.916083333,0.012262306]}

diversity = {"CQL": [2.837996667,2.826167251],
             "IQL": [5.256766667,3.98965323],
             "BC": [25.93212333,9.610423347],
             "rebalanced GAIL": [26.41899,3.953382933],
             "Dataset-GFN":[23.63407333,10.19479608],
             "Proxy-GFN": [11.32,0.67],
             "COFlowNet":[14.93218667,3.589191083],
             "TD-GFN (Ours)":[29.13946333,5.872772066]}

method_colors = {
        'TD-GFN (Ours)': '#e41a1c',
        'Proxy-GFN': '#e7c66b',
        'COFlowNet' : '#377eb8',
        'Dataset-GFN': '#4daf4a',
        'CQL': '#ff7f00',
        'IQL': '#f781bf',
        'BC': '#a65628',
        'rebalanced GAIL': '#984ea3',
    }

import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 设置绘图风格
sns.set(style="whitegrid")
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3
plt.rcParams['ytick.labelsize'] = 24  # 设置y轴刻度字号
plt.rcParams['legend.fontsize'] = 24  # 设置图例字号
plt.rcParams['legend.handletextpad'] = 0.5  # 减小图例中颜色块和文字之间的间距
plt.rcParams['legend.columnspacing'] = 1.0  # 减小图例列之间的间距

# 准备数据
methods = list(reward.keys())
reward_values = [r[0] for r in reward.values()]
reward_errors = [r[1] for r in reward.values()]
diversity_values = [d[0] for d in diversity.values()]
diversity_errors = [d[1] for d in diversity.values()]

# 创建图形
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(28, 6), gridspec_kw={'wspace': 0.15})

# 设置errorbar样式
error_kw = dict(ecolor='black', capsize=5, capthick=1, elinewidth=1.5)

# 绘制reward柱状图
colors = [method_colors[method] for method in methods]
bars1 = ax1.bar(range(len(methods)), reward_values, yerr=reward_errors, 
                color=colors, error_kw=error_kw)
ax1.set_title('Reward', fontsize=32, pad=12, fontweight='bold')
ax1.set_xticks([])  # 移除x轴刻度
ax1.set_ylim(0.5, None)

# 绘制diversity柱状图
bars2 = ax2.bar(range(len(methods)), diversity_values, yerr=diversity_errors, 
                color=colors, error_kw=error_kw)
ax2.set_title('Diversity', fontsize=32, pad=12, fontweight='bold')
ax2.set_xticks([])  # 移除x轴刻度

# 调整布局
plt.tight_layout()

# 创建自定义图例
legend_elements = []
for method in methods:
    if method == "TD-GFN (Ours)":
        legend_elements.append(plt.Rectangle((0,0),1,1, facecolor=method_colors[method], 
                                           label=method, edgecolor='black'))
    else:
        legend_elements.append(plt.Rectangle((0,0),1,1, facecolor=method_colors[method], 
                                           label=method))

# 添加图例
legend = fig.legend(handles=legend_elements, loc='upper center', 
                   bbox_to_anchor=(0.51, 0.08), ncol=len(methods), frameon=True)

# 设置图例中"TD-GFN (Ours)"的字体为粗体
for text in legend.get_texts():
    if text.get_text() == "TD-GFN (Ours)":
        text.set_fontweight('bold')

# 保存图片
plt.savefig('pictures/reward_diversity_comparison.pdf', dpi=300, bbox_inches='tight')
plt.close()
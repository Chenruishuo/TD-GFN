import matplotlib.pyplot as plt
import numpy as np

# 使用专业、出版物质量的风格
plt.style.use('seaborn-v0_8-paper')
# 设置全局字体为更经典的衬线字体，提升学术感
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'dejavuserif' # 确保数学文本字体匹配

# --- 数据 ---
methods = ['TD-GFN (Ours)', 'QM-COFlowNet', 'FM-COFlowNet', 'Proxy-GFN', 'Oracle-GFN', 'Dataset-GFN']
reward_10 = np.array([7.733, 7.611, 7.582, 7.625, 7.718, 7.550])
convergence = np.array([2.749e4, 4.423e4, 5.829e4, 43.735e4, 44.141e4, 6.030e4])


# --- 绘图配置 ---
# 为每种方法定义独特的颜色和标记
style_guide = {
    'TD-GFN (Ours)': {'color': '#d62728', 'marker': '*'},
    'QM-COFlowNet': {'color': '#1f77b4', 'marker': 's'},
    'FM-COFlowNet': {'color': '#2ca02c', 'marker': 'D'},
    'Proxy-GFN': {'color': '#ff7f0e', 'marker': '^'},
    'Oracle-GFN': {'color': '#984ea3', 'marker': 'o'},
    'Dataset-GFN': {'color': '#9467bd', 'marker': 'X'}
}

# --- 创建图表 ---
fig, ax = plt.subplots(figsize=(6, 4))

# 绘制每个数据点 (不带误差棒)
for i, method in enumerate(methods):
    markersize = 20 if method == 'TD-GFN (Ours)' else 10
    ax.plot(
        convergence[i],
        reward_10[i],
        marker=style_guide[method]['marker'],
        color=style_guide[method]['color'],
        markersize=markersize,
        linestyle='None',
        markeredgewidth=1.5,
        markeredgecolor='black',
        alpha=0.9
    )

# --- 手动精调文本标注 ---
label_settings = {
    # method: (x_offset, y_offset), horizontal_alignment, vertical_alignment
    'TD-GFN (Ours)': ((12, -5), 'left', 'top'),
    'QM-COFlowNet': ((12, 5), 'left', 'bottom'),
    'FM-COFlowNet': ((15, 5), 'left', 'center'),
    'Proxy-GFN': ((-12, 0), 'right', 'center'),
    'Oracle-GFN': ((-12, 0), 'right', 'center'),
    'Dataset-GFN': ((12, 0), 'left', 'center')
}

for i, method in enumerate(methods):
    fontweight = 'bold' if method == 'TD-GFN (Ours)' else 'normal'
    offsets, ha, va = label_settings[method]
    
    ax.annotate(method,
                xy=(convergence[i], reward_10[i]),
                xytext=offsets,
                textcoords='offset points',
                color=style_guide[method]['color'],
                fontsize=14,
                fontweight=fontweight,
                ha=ha,
                va=va
               )

# --- 美学与格式化 ---
ax.set_xscale('log')
ax.set_xlabel('Convergence', fontsize=15, fontname='serif')
ax.set_ylabel('Top-10 Reward', fontsize=15, fontname='serif')
ax.set_ylim(7.53, 7.78)

# 添加虚线网格
ax.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)

ax.tick_params(axis='both', which='major', labelsize=13, direction='in')
ax.tick_params(axis='both', which='minor', direction='in')
ax.xaxis.get_offset_text().set_fontsize(13)

for spine in ax.spines.values():
    spine.set_edgecolor('grey')

# --- 显示并保存 ---
plt.tight_layout(pad=1.2)
plt.savefig('pictures/exp_data/stars.pdf', dpi=500)
plt.show()

print("Final plot saved as 'stars_final.pdf'")
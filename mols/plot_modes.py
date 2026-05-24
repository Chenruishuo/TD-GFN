# exp_data/replay_size-400/dataType-expert.pt/method-bc_imitation/seed-0/metrics.csv
import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np
from matplotlib.ticker import ScalarFormatter

def plot(methods, seeds):
    # 设置全局字体大小
    plt.rcParams.update({'font.size': 14})
    
    # 创建图形和子图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    for method in methods:
        # 存储当前method的所有seed的数据
        all_states_visited = []
        all_modes_7_0 = []
        all_modes_7_5 = []
        
        # 读取每个seed的数据
        for seed in seeds:
            file_path = f"exp_data/obj-{method}/seed-{seed}/metrics.csv"
            if os.path.exists(file_path):
                try:
                    df = pd.read_csv(file_path)
                    # 确保数据列存在
                    if all(col in df.columns for col in ["train/states_visited", 
                                 "eval/num_modes_above_7_0", 
                                 "eval/num_modes_above_7_5"]):
                        all_states_visited.append(df['train/states_visited'].values)
                        all_modes_7_0.append(df['eval/num_modes_above_7_0'].values)
                        all_modes_7_5.append(df['eval/num_modes_above_7_5'].values)
                    else:
                        print(f"Warning: Missing columns in {file_path}")
                except Exception as e:
                    print(f"Error reading {file_path}: {str(e)}")
        
        if not all_states_visited:
            print(f"No valid data found for method {method}!")
            continue
        
        # 转换为numpy数组
        all_states_visited = np.array(all_states_visited)
        all_modes_7_0 = np.array(all_modes_7_0)
        all_modes_7_5 = np.array(all_modes_7_5)

        if method == 'brave':
            all_states_visited = all_states_visited*3
            all_modes_7_0 = all_modes_7_0*3
            all_modes_7_5 = all_modes_7_5*3
        
        # 获取当前方法的颜色
        color = method_colors[method]
        
        # 计算均值和标准差
        mean_states = np.mean(all_states_visited, axis=0)[::2]
        mean_modes_7_0 = np.mean(all_modes_7_0, axis=0)[::2]
        mean_modes_7_5 = np.mean(all_modes_7_5, axis=0)[::2]
        std_modes_7_0 = np.std(all_modes_7_0, axis=0)[::2]
        std_modes_7_5 = np.std(all_modes_7_5, axis=0)[::2]
        # import pdb; pdb.set_trace()

        
        ax1.plot(mean_states, mean_modes_7_0, color=color, linestyle='-', linewidth=2.5, label=f'{method_names[method]}')
        ax1.fill_between(mean_states, 
                        mean_modes_7_0 - std_modes_7_0,
                        mean_modes_7_0 + std_modes_7_0, 
                        alpha=0.2, color=color)
    

        ax2.plot(mean_states, mean_modes_7_5, color=color, linestyle='-', linewidth=2.5, label=f'{method_names[method]}')
        ax2.fill_between(mean_states, 
                        mean_modes_7_5 - std_modes_7_5,
                        mean_modes_7_5 + std_modes_7_5,
                        alpha=0.2, color=color)
    
    # 设置图表属性
    ax1.set_xlabel('States Visited', fontsize=24)
    ax1.set_ylabel('Modes Found with R > 7', fontsize=24)
    ax1.grid(True, color='gray', alpha=0.3, linestyle='--')
    ax1.set_xlim(0, 300000)
    ax1.set_ylim(0, 500)
    legend = ax1.legend(fontsize=18)
    for text in legend.get_texts():
        if text.get_text() == method_names['dac-fm-1.0']:
            text.set_weight('bold')
    
    ax2.set_xlabel('States Visited', fontsize=24)
    ax2.set_ylabel('Modes Found with R > 7.5', fontsize=24)
    ax2.grid(True, color='gray', alpha=0.3, linestyle='--')
    ax2.set_xlim(0, 300000)
    ax2.set_ylim(0, 70)
    # ax2.legend(fontsize=16)
    
    # 设置x轴为科学计数法
    for ax in [ax1, ax2]:
        ax.xaxis.set_major_formatter(ScalarFormatter(useMathText=True))
        ax.ticklabel_format(style='sci', axis='x', scilimits=(4,4))  # 固定使用10^4
        ax.xaxis.offsetText.set_fontsize(20)
    # ax1.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    # ax1.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
    # ax1.yaxis.offsetText.set_fontsize(16)
    
    # 设置刻度标签大小
    ax1.tick_params(axis='both', which='major', labelsize=20)
    ax2.tick_params(axis='both', which='major', labelsize=20)

    # # 给两个子图设置总标题
    # type = dataType.split('.')[0]
    # type = type.capitalize()
    # title = f"{type}"
    # if set_size:
    #     title += f"-{replay_size}"
    # if idx is not None:
    #     title = f'({idx}) ' + title
    # fig.suptitle(title, fontsize=22, y=1, fontweight='bold')
    
    # 创建保存目录
    os.makedirs(f"pictures/exp_data/", exist_ok=True)
    
    # 调整布局并保存
    # plt.tight_layout()
    plt.savefig(f"pictures/exp_data/modes_found.pdf", dpi=300, bbox_inches='tight')

if __name__ == "__main__":
    methods = ['dac-fm-1.0', 'online', 'qm', 'fm', 'fm-wo', 'cql', 'iql','brave'] #'bc_imitation', 'gail_imitation-0.0']
    method_names = {
        'dac-fm-1.0': 'TD-GFN (Ours)',
        'online': 'Proxy-GFN',
        'fm': 'FM-COFlowNet',
        'qm': 'QM-COFlowNet',
        'fm-wo': 'Dataset-GFN',
        'cql': 'CQL',
        'iql': 'IQL',
        'brave': 'BraVE',
        'dac-qm-1.0': 'QM-TD-GFN'
        # 'bc_imitation': 'BC',
        # 'gail_imitation-0.0': 'GAIL',
    }
    method_colors = {
        'dac-fm-1.0': '#e41a1c',
        'online': '#e7c66b',
        'fm': '#377eb8',
        'qm' : '#05b9e2',
        'fm-wo': '#4daf4a',
        'cql': '#ff7f00',
        'iql': '#f781bf',
        'brave': '#a65628',
        'dac-qm-1.0': '#984ea3',
        # 'bc_imitation': '#a65628',
        # 'gail_imitation-0.0': '#984ea3',
    }

    plot(methods=methods, seeds=[0, 1, 2])
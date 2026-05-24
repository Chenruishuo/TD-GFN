# exp_data/replay_size-400/dataType-expert.pt/method-bc/seed-0/metrics.csv
import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np
from matplotlib.ticker import ScalarFormatter

def plot(replay_size, dataType, methods, seeds, name='', idx = None, set_size=False, legend=True):
    # 设置全局字体大小
    plt.rcParams.update({'font.size': 14})
    
    # 创建图形和子图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    for method in methods:
        # 存储当前method的所有seed的数据
        all_states_visited = []
        all_l1_distances = []
        all_modes_found = []
        
        # 读取每个seed的数据
        for seed in seeds:
            file_path = f"exp_data/replay_size-{replay_size}/dataType-{dataType}/method-{method}/seed-{seed}/metrics.csv"
            if os.path.exists(file_path):
                try:
                    df = pd.read_csv(file_path)
                    # 确保数据列存在
                    if all(col in df.columns for col in ['train/states_visited', 'eval/empirical_L1_distance', 'train/num_modes_found']):
                        all_states_visited.append(df['train/states_visited'].values)
                        all_l1_distances.append(df['eval/empirical_L1_distance'].values)
                        all_modes_found.append(df['train/num_modes_found'].values)
                    else:
                        print(f"Warning: Missing columns in {file_path}")
                except Exception as e:
                    print(f"Error reading {file_path}: {str(e)}")
        
        if not all_states_visited:
            print(f"No valid data found for method {method}!")
            continue
        
        # 转换为numpy数组
        all_states_visited = np.array(all_states_visited)
        all_l1_distances = np.array(all_l1_distances)
        all_modes_found = np.array(all_modes_found)
        
        # 获取当前方法的颜色
        color = method_colors[method]
        
        # 对于BC和GAIL，只取最后一个值
        if method in ['bc', 'dac_imitation']:
            # 获取最后一个值
            last_l1 = all_l1_distances[:, -1]
            last_modes = all_modes_found[:, -1]
            
            # 计算均值和标准差
            mean_l1 = np.mean(last_l1)
            mean_modes = np.mean(last_modes)
            std_l1 = np.std(last_l1)
            std_modes = np.std(last_modes)
            
            # 限制标准差范围
            l1_min = max(0, mean_l1 - std_l1)
            l1_max = mean_l1 + std_l1
            modes_min = max(0, mean_modes - std_modes)
            modes_max = min(16, mean_modes + std_modes)  # 假设最大模式数为16
            
            # 绘制水平线
            label = f'{method_names[method]}'
            if method == 'dac_backward':
                label = r'$\mathbf{' + label + '}$'
            ax1.axhline(y=mean_l1, color=color, linestyle='-', linewidth=2.5, label=label)
            ax1.axhspan(l1_min, l1_max, alpha=0.2, color=color)
            
            ax2.axhline(y=mean_modes, color=color, linestyle='-', linewidth=2.5, label=label)
            ax2.axhspan(modes_min, modes_max, alpha=0.2, color=color)
        else:
            # 计算均值和标准差
            mean_states = np.mean(all_states_visited, axis=0)
            mean_l1 = np.mean(all_l1_distances, axis=0)
            mean_modes = np.mean(all_modes_found, axis=0)
            std_l1 = np.std(all_l1_distances, axis=0)
            std_modes = np.std(all_modes_found, axis=0)
            
            # 处理NaN值
            valid_l1 = ~np.isnan(mean_l1) & ~np.isnan(std_l1)
            valid_modes = ~np.isnan(mean_modes) & ~np.isnan(std_modes)
            
            # 限制标准差范围
            l1_min = np.maximum(0, mean_l1 - std_l1)
            l1_max = mean_l1 + std_l1
            modes_min = np.maximum(0, mean_modes - std_modes)
            modes_max = np.minimum(16, mean_modes + std_modes)  # 假设最大模式数为16
            
            # 绘制第一个子图：L1距离 vs states_visited
            if np.any(valid_l1):
                label = f'{method_names[method]}'
                ax1.plot(mean_states[valid_l1], mean_l1[valid_l1], color=color, linestyle='-', linewidth=2.5, label=label)
                ax1.fill_between(mean_states[valid_l1], 
                                l1_min[valid_l1], 
                                l1_max[valid_l1], 
                                alpha=0.2, color=color)
            
            # 绘制第二个子图：modes found vs states_visited
            if np.any(valid_modes):
                label = f'{method_names[method]}'
                ax2.plot(mean_states[valid_modes], mean_modes[valid_modes], color=color, linestyle='-', linewidth=2.5, label=label)
                ax2.fill_between(mean_states[valid_modes], 
                                modes_min[valid_modes], 
                                modes_max[valid_modes], 
                                alpha=0.2, color=color)
    
    # 设置图表属性
    ax1.set_xlabel('States Visited', fontsize=18)
    ax1.set_ylabel('Empirical L1 Error', fontsize=18)
    ax1.set_xlim(0, 600000)
    ax1.grid(True)
    # ax1.legend()
    
    ax2.set_xlabel('States Visited', fontsize=18)
    ax2.set_ylabel('Modes Found (max=16)', fontsize=18)
    ax2.set_xlim(0, 60000)
    if name=='larger' and dataType=='bad_20^4.pt':
        ax2.set_xlim(0, 200000)
    ax2.grid(True)
    if legend:
        legend = ax2.legend(fontsize=14)
        # 设置dac_backward的图例为粗体
        for text in legend.get_texts():
            if text.get_text() == method_names['dac_backward']:
                text.set_weight('bold')
    
    # 设置x轴为科学计数法
    for ax in [ax1, ax2]:
        ax.xaxis.set_major_formatter(ScalarFormatter(useMathText=True))
        ax.ticklabel_format(style='sci', axis='x', scilimits=(4,4))  # 固定使用10^4
        ax.xaxis.offsetText.set_fontsize(16)
    ax1.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax1.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
    ax1.yaxis.offsetText.set_fontsize(16)
    
    # 设置刻度标签大小
    ax1.tick_params(axis='both', which='major', labelsize=16)
    ax2.tick_params(axis='both', which='major', labelsize=16)

    # 给两个子图设置总标题
    type = dataType.split('.')[0]
    type = type.capitalize()
    title = f"{type}"
    if set_size:
        if replay_size==20000:
            title += "-1500"
        elif replay_size==2000:
            title += "-150"
        else:
            title += "-30"
    if idx is not None:
        title = f'({idx}) ' + title
    fig.suptitle(title, fontsize=22, y=1, fontweight='bold')
    
    # 创建保存目录
    os.makedirs(f"pictures/exp_data/", exist_ok=True)
    
    # 调整布局并保存
    # plt.tight_layout()
    plt.savefig(f"pictures/exp_data/r-{replay_size}_d-{dataType}_{name}.pdf", dpi=300, bbox_inches='tight')

if __name__ == "__main__":
    replay_sizes = [20000,2000]
    dataTypes = ['expert.pt','mixed.pt']
    methods = ['dac_backward', 'cfn', 'gfn', 'cql', 'iql', 'bc', 'dac_imitation']
    method_names = {
        'dac_backward': 'TD-GFN (Ours)',
        'dac_backward_tb_fix': 'TD-GFN (TB)',
        'cfn': 'COFlowNet',
        'gfn': 'Dataset-GFN',
        'cql': 'CQL',
        'iql': 'IQL',
        'bc': 'BC',
        'dac_imitation': 'rebalanced GAIL',
        'cfn-1.0': 'COFlowNet with rebalancing',
        'dac_gfn': 'TD-GFN w/o rebalancing',
        'dac_backward_no-prune': 'No pruning',
        'masked_gfn': 'Dataset pruning',
        'dac_vanilla_backward': 'Uniform backward sampling',
        'cql_dac_backward': 'TD-CQL'
    }
    method_colors = {
        'dac_backward': '#e41a1c',
        'cfn': '#377eb8',
        'dac_backward_tb_fix': '#4daf4a',
        'gfn': '#4daf4a',
        'cql': '#ff7f00',
        'iql': '#f781bf',
        'bc': '#a65628',
        'dac_imitation': '#984ea3',
        'dac_gfn': '#ff7f00',
        'cfn-1.0': '#984ea3',
        'dac_backward_no-prune': '#4daf4a',
        'masked_gfn': '#ff7f00',
        'dac_vanilla_backward': '#984ea3',
        'cql_dac_backward':'#377eb8',
    }
    # # noise
    # set_idx = True
    # cur_idx = 'a'
    # legend = True
    # for replay_size in replay_sizes:
    #     for dataType in dataTypes:
    #         plot(replay_size=replay_size, dataType=dataType, methods=methods, seeds=[0, 1, 2], idx=None if not set_idx else cur_idx, set_size=True, legend=legend)
    #         cur_idx = chr(ord(cur_idx) + 1)
    #         legend = False

    # # few
    # set_idx = True
    # cur_idx = 'a'
    # dataTypes = ['expert.pt', 'mixed.pt']
    # replay_sizes = [400]
    # legend = True
    # for replay_size in replay_sizes:
    #     for dataType in dataTypes:
    #         plot(replay_size=replay_size, dataType=dataType, methods=methods, seeds=[0, 1, 2], idx=None if not set_idx else cur_idx, set_size=True, legend=legend)
    #         cur_idx = chr(ord(cur_idx) + 1)
    #         legend = False

    # # quality
    # set_idx = True
    # cur_idx = 'a'
    # r_d = [('median.pt', 20000), ('bad.pt', 20000)]
    # legend = True
    # for dataType, replay_size in r_d:
    #     plot(replay_size=replay_size, dataType=dataType, methods=methods, seeds=[0, 1, 2], idx=None if not set_idx else cur_idx, legend=legend)
    #     cur_idx = chr(ord(cur_idx) + 1)
    #     legend = False

    # # rebalancing
    # set_idx = True
    # cur_idx = 'a'
    # r_d = [('expert.pt', 20000), ('bad.pt', 20000)]
    # methods = ['dac_backward', 'dac_gfn', 'cfn', 'cfn-1.0']
    # legend = True
    # for dataType, replay_size in r_d:
    #     plot(replay_size=replay_size, dataType=dataType, methods=methods, seeds=[0, 1, 2], idx=None if not set_idx else cur_idx, name='rebalancing', legend=legend)
    #     cur_idx = chr(ord(cur_idx) + 1)
    #     legend = False

    # # pruning
    # set_idx = False
    # cur_idx = 'a'
    # r_d = [('mixed.pt', 20000)]
    # methods = ['dac_backward', 'dac_backward_no-prune', 'masked_gfn', 'dac_vanilla_backward']
    # # method_names['dac_backward'] = "TD-GFN (Ours)"
    # legend = True
    # for dataType, replay_size in r_d:
    #     plot(replay_size=replay_size, dataType=dataType, methods=methods, seeds=[0, 1, 2], idx=None if not set_idx else cur_idx, name='pruning', legend=legend)
    #     cur_idx = chr(ord(cur_idx) + 1)
    #     legend = False

    # # rl
    # set_idx = True
    # cur_idx = 'a'
    # r_d = [('expert.pt', 20000), ('mixed.pt', 20000)]
    # methods = ['dac_backward', 'gfn', 'cql_dac_backward', 'cql']
    # legend = True
    # for dataType, replay_size in r_d:
    #     plot(replay_size=replay_size, dataType=dataType, methods=methods, seeds=[0, 1, 2], idx=None if not set_idx else cur_idx, name='rl', legend=legend)
    #     cur_idx = chr(ord(cur_idx) + 1)
    #     legend = False
    
    # # tb
    # set_idx = True
    # cur_idx = 'a'
    # r_d = [('expert.pt', 20000), ('mixed.pt', 20000), ('median.pt', 20000), ('bad.pt', 20000)]
    # method_names['dac_backward'] = "TD-GFN (FM)"
    # methods = ['dac_backward', 'dac_backward_tb_fix','cfn']
    # legend = True
    # for dataType, replay_size in r_d:
    #     plot(replay_size=replay_size, dataType=dataType, methods=methods, seeds=[0, 1, 2], idx=None if not set_idx else cur_idx, name='tb', legend=legend)
    #     cur_idx = chr(ord(cur_idx) + 1)
    #     legend = False

    # larger
    set_idx = True
    cur_idx = 'a'
    r_d = [('expert_20^4.pt', 20000), ('mixed_20^4.pt', 20000), ('median_20^4.pt', 20000), ('bad_20^4.pt', 20000)]
    methods = ['dac_backward', 'cfn']
    legend = True
    for dataType, replay_size in r_d:
        plot(replay_size=replay_size, dataType=dataType, methods=methods, seeds=[0, 1, 2], idx=None if not set_idx else cur_idx, name='larger', legend=legend)
        cur_idx = chr(ord(cur_idx) + 1)
        legend = False
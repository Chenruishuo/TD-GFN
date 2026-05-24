# exp_data/replay_size-400/dataType-expert.pt/method-bc/seed-0/metrics.csv
import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np
import json
from matplotlib.ticker import ScalarFormatter

def plot(replay_size, dataTypes, seeds, name='', idx = None, set_size=False, legend=True):
    # 设置全局字体大小
    plt.rcParams.update({'font.size': 14})
    
    # 读取数据集的基础L1错误和modes信息
    base_dataType = dataTypes[0]  # 获取基础数据类型（如expert.pt）
    json_file = f"{base_dataType.split('.')[0]}_{replay_size}.json"
    dataset_l1_error = None
    dataset_modes_found = None
    
    if os.path.exists(json_file):
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
                dataset_l1_error = data.get('l1_error', None)
                dataset_modes_found = data.get('num_modes_found', None)
                print(f"Dataset L1 error from {json_file}: {dataset_l1_error}")
                print(f"Dataset modes found from {json_file}: {dataset_modes_found}")
        except Exception as e:
            print(f"Error reading {json_file}: {e}")
    else:
        print(f"JSON file not found: {json_file}")
    
    # 创建图形和子图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # 定义方法列表
    methods = ['dac_backward', 'cfn']
    method_styles = {'dac_backward': '-', 'cfn': '--'}
    method_labels = {'dac_backward': 'TD-GFN', 'cfn': 'COFlowNet'}
    method_alphas = {'dac_backward': 1.0, 'cfn': 0.6}  # COFlowNet更透明
    method_linewidths = {'dac_backward': 2.5, 'cfn': 1.5}  # COFlowNet更细
    
    for dataType in dataTypes:
        # 获取当前数据类型的颜色
        color = dataType_colors[dataType]
        
        # 为每个方法绘制数据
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
                print(f"No valid data found for dataType {dataType} with method {method}!")
                continue
            
            # 转换为numpy数组
            all_states_visited = np.array(all_states_visited)
            all_l1_distances = np.array(all_l1_distances)
            all_modes_found = np.array(all_modes_found)
            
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
                if 'uniform' in dataType:
                    label = f'Uniform ({method_labels[method]})'
                elif 'target' in dataType:
                    label = f'Rule-based ({method_labels[method]})'
                else:
                    label = f'GFN ({method_labels[method]})'
                ax1.plot(mean_states[valid_l1], mean_l1[valid_l1], color=color, 
                        linestyle=method_styles[method], linewidth=method_linewidths[method], 
                        alpha=method_alphas[method], label=label)
                ax1.fill_between(mean_states[valid_l1], 
                                l1_min[valid_l1], 
                                l1_max[valid_l1], 
                                alpha=0.2 * method_alphas[method], color=color)
            
            # 绘制第二个子图：modes found vs states_visited
            if np.any(valid_modes):
                if 'uniform' in dataType:
                    label = f'Uniform ({method_labels[method]})'
                elif 'target' in dataType:
                    label = f'Rule-based ({method_labels[method]})'
                else:
                    label = f'GFN ({method_labels[method]})'
                ax2.plot(mean_states[valid_modes], mean_modes[valid_modes], color=color, 
                        linestyle=method_styles[method], linewidth=method_linewidths[method], 
                        alpha=method_alphas[method], label=label)
                ax2.fill_between(mean_states[valid_modes], 
                                modes_min[valid_modes], 
                                modes_max[valid_modes], 
                                alpha=0.2 * method_alphas[method], color=color)
    
    # 添加数据集表现的灰色虚线
    if dataset_l1_error is not None:
        ax1.axhline(y=dataset_l1_error, color='gray', linestyle='--', linewidth=2, 
                   label='Dataset Performance', alpha=0.8)
    
    # 添加数据集modes的灰色虚线
    if dataset_modes_found is not None:
        ax2.axhline(y=dataset_modes_found, color='gray', linestyle='--', linewidth=2, 
                   label='Dataset Performance', alpha=0.8)
    
    # 设置图表属性
    ax1.set_xlabel('States Visited', fontsize=18)
    ax1.set_ylabel('Empirical L1 Error', fontsize=18)
    ax1.set_xlim(0, 600000)
    ax1.grid(True)
    # ax1.legend()
    
    ax2.set_xlabel('States Visited', fontsize=18)
    ax2.set_ylabel('Modes Found (max=16)', fontsize=18)
    ax2.set_xlim(0, 60000)
    ax2.grid(True)
    if legend:
        # 为modes图添加图例
        legend = ax2.legend(fontsize=12, loc='best')
        
        # 设置图例样式
        for text in legend.get_texts():
            if '(TD-GFN)' in text.get_text():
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
    type = dataTypes[0].split('.')[0]
    type = type.capitalize()
    title = f"{type}"
    if idx is not None:
        title = f'({idx}) ' + title
    fig.suptitle(title, fontsize=22, y=1, fontweight='bold')
    
    # 创建保存目录
    os.makedirs(f"pictures/exp_data/", exist_ok=True)
    
    # 调整布局并保存
    # plt.tight_layout()
    plt.savefig(f"pictures/exp_data/datasets-{dataTypes[0]}.pdf", dpi=300, bbox_inches='tight')

if __name__ == "__main__":
    dataType_colors = {
        'expert.pt': '#e41a1c',
        'mixed.pt': '#e41a1c',
        'median.pt': '#e41a1c',
        'bad.pt': '#e41a1c',
        'expert_backward_uniform.pt': '#377eb8',
        'mixed_backward_uniform.pt': '#377eb8',
        'median_backward_uniform.pt': '#377eb8',
        'bad_backward_uniform.pt': '#377eb8',
        'expert_backward_target.pt': '#4daf4a',
        'mixed_backward_target.pt': '#4daf4a',
        'median_backward_target.pt': '#4daf4a',
        'bad_backward_target.pt': '#4daf4a',
    }
    set_idx = True
    cur_idx = 'a'
    legend = True
    replay_size = 20000
    dataTypes_list = [
        ['expert.pt', 'expert_backward_uniform.pt', 'expert_backward_target.pt'],
        ['mixed.pt', 'mixed_backward_uniform.pt', 'mixed_backward_target.pt'],
        ['median.pt', 'median_backward_uniform.pt', 'median_backward_target.pt'],
        ['bad.pt', 'bad_backward_uniform.pt', 'bad_backward_target.pt'],
    ]
    for dataTypes in dataTypes_list:
        plot(replay_size=replay_size, dataTypes=dataTypes, seeds=[0, 1, 2], idx=None if not set_idx else cur_idx, legend=legend)
        cur_idx = chr(ord(cur_idx) + 1)
        legend = False
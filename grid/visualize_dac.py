import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import networkx as nx
from collections import defaultdict
import os
import argparse
import traceback
from matplotlib.patches import Patch
import matplotlib as mpl
from matplotlib.backends.backend_pdf import PdfPages

# 导入环境和DAC模型
from dac_gfn import GridEnv, DAC, tf, _dev, set_device, func_corners

parser = argparse.ArgumentParser()
parser.add_argument("--dataType", type=str, default="mixed_8^2.pt")
parser.add_argument("--sigma_coef", type=float, default=1)
parser.add_argument("--replay_size", type=int, default=400)
my_args = parser.parse_args()
model_path = {"expert_8^2.pt":f"models/dac-1.0_expert_8^2.pt_8^2_data-{my_args.replay_size}_epoch-3000/seed-0.pt",
              "mixed_8^2.pt":f"models/dac-1.0_mixed_8^2.pt_8^2_data-{my_args.replay_size}_epoch-5000/seed-0.pt"}\
              [my_args.dataType]

# 设置论文级别的图表样式
def set_paper_style():
    plt.style.use('seaborn-v0_8-paper')
    
    # 设置字体
    plt.rcParams.update({
        'font.size': 10,
        'axes.labelsize': 11,
        'axes.titlesize': 12,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 9,
        'figure.titlesize': 14
    })
    
    # 设置线条样式
    plt.rcParams['axes.linewidth'] = 0.8
    plt.rcParams['lines.linewidth'] = 1.5
    plt.rcParams['grid.linewidth'] = 0.5
    
    # 设置颜色
    plt.rcParams['axes.edgecolor'] = 'black'
    plt.rcParams['axes.facecolor'] = 'white'

# 调用样式设置函数
set_paper_style()

def setup():
    print("开始设置...")
    try:
        # 设置设备
        device = torch.device("cpu")
        set_device(device)
        
        # 创建环境
        horizon = 8
        ndim = 2
        print("创建环境...")
        env = GridEnv(horizon, ndim, func=func_corners, allow_backward=False)
        
        # 创建模拟的args对象
        class Args:
            pass
        
        args = Args()
        args.device = "cpu"
        args.disc_lr = 3e-5
        args.actor_lr = 1e-5
        args.n_hid = 256
        args.n_layers = 2
        args.ensemble = False
        args.clip_grad_norm = 1.0
        args.horizon = horizon
        args.ndim = ndim
        args.use_per = False
        args.num_per_bin = 100
        args.correct_coef = 1.0
        args.sigma_coef = my_args.sigma_coef
        
        # 加载专家数据
        print("加载专家数据...")
        data = torch.load(my_args.dataType)
        data = data[-my_args.replay_size:]
        print(f"加载了 {len(data)} 条数据")
        
        # 创建空的replay buffer
        mock_replay = []
        
        # 加载预训练的DAC模型
        print("加载DAC模型...")
        dac = DAC(args, mock_replay, env)  # 创建DAC模型实例
        dac.load_model(model_path)  # 加载预训练模型
        print("DAC模型加载完成")
        
        return env, data, dac
    except Exception as e:
        print(f"设置过程出错: {e}")
        traceback.print_exc()
        raise

def state_to_coords(s, horizon):
    """将状态转换为图中的坐标"""
    try:
        if isinstance(s, torch.Tensor):
            s = s.reshape(-1, 2, horizon)
            x_idx = torch.argmax(s[:, 0], dim=-1)
            y_idx = torch.argmax(s[:, 1], dim=-1)
            # 返回元组形式，而不是NumPy数组
            if len(x_idx) == 1:
                return (int(x_idx[0]), int(y_idx[0]))
            else:
                return tuple(zip(x_idx.cpu().numpy(), y_idx.cpu().numpy()))
        else:
            # 处理单个状态的情况
            s = torch.tensor(s).reshape(2, horizon)
            x_idx = torch.argmax(s[0])
            y_idx = torch.argmax(s[1])
            return (int(x_idx.item()), int(y_idx.item()))
    except Exception as e:
        print(f"坐标转换出错: {e}, 输入状态: {s}")
        traceback.print_exc()
        raise

def build_graph(horizon, states_rewards):
    """构建网络图并计算节点的奖励值"""
    print("构建图...")
    try:
        G = nx.DiGraph()
        
        # 添加所有节点
        for i in range(horizon):
            for j in range(horizon):
                G.add_node((i, j))
                
        # 添加边
        for i in range(horizon):
            for j in range(horizon):
                # 向右移动
                if i + 1 < horizon:
                    G.add_edge((i, j), (i+1, j), action=0)
                # 向上移动
                if j + 1 < horizon:
                    G.add_edge((i, j), (i, j+1), action=1)
        
        # 设置节点奖励
        for node in G.nodes():
            i, j = node
            # 创建状态表示
            state = torch.zeros(2, horizon)
            state[0, i] = 1
            state[1, j] = 1
            state = state.flatten()
            
            # 获取状态对应的奖励值
            s_x = tf([0] * 2)
            s_x[0] = i * (2.0 / (horizon - 1)) - 1.0
            s_x[1] = j * (2.0 / (horizon - 1)) - 1.0
            reward = func_corners(s_x).item()
            
            G.nodes[node]['reward'] = reward
            G.nodes[node]['state'] = state
        
        print(f"图构建完成，共有 {len(G.nodes())} 个节点和 {len(G.edges())} 条边")
        return G
    except Exception as e:
        print(f"构建图出错: {e}")
        traceback.print_exc()
        raise

def count_expert_edges(G, expert_data, horizon):
    """根据专家数据统计每条边的经过次数"""
    print("统计专家数据...")
    try:
        edge_counts = defaultdict(int)
        
        sample_count = 0
        for s, a, _, sp, d in expert_data:
            if sample_count < 3:  # 打印前几个样本进行调试
                print(f"样本 {sample_count}: 状态={s.shape}, 动作={a}, 下一状态={sp.shape}")
                
            # 将状态转换为坐标 (确保返回的是可哈希的元组)
            s_coords = state_to_coords(s, horizon)
            sp_coords = state_to_coords(sp, horizon)
            if d:
                G.nodes[sp_coords]['end'] = True
            
            if sample_count < 3:
                print(f"  转换后的坐标: {s_coords} -> {sp_coords}")
                
            # 更新边的计数
            if a < 2:  # 只考虑移动动作，不考虑停止动作
                edge_counts[(s_coords, sp_coords)] += 1
                
            sample_count += 1
        
        # 将计数添加到图的边属性
        max_count = max(edge_counts.values()) if edge_counts else 1
        print(f"找到 {len(edge_counts)} 条边的专家数据")
        
        # 输出一些边计数示例
        count = 0
        for (start, end), freq in edge_counts.items():
            if count < 5:
                print(f"  边 {start} -> {end}: 频率 {freq}")
            count += 1
        
        for edge in G.edges():
            start, end = edge
            count = edge_counts.get(((start[0], start[1]), (end[0], end[1])), 0)
            G.edges[edge]['expert_count'] = count
            G.edges[edge]['expert_weight'] = count / max_count if max_count > 0 else 0
        
        print(f"专家数据统计完成，最大边计数: {max_count}")
        return G
    except Exception as e:
        print(f"统计专家数据出错: {e}")
        traceback.print_exc()
        raise

def calculate_edge_rewards(G, dac, horizon):
    """使用DAC模型计算每条边的imitation reward"""
    print("计算边奖励...")
    try:
        for edge in G.edges():
            start, end = edge
            action = G.edges[edge]['action']
            
            # 创建状态和动作表示
            state = torch.zeros(2 * horizon)
            state[0 * horizon + start[0]] = 1
            state[1 * horizon + start[1]] = 1
            
            action_one_hot = torch.zeros(3)  # 2维动作+停止动作
            action_one_hot[action] = 1
            
            # 计算imitation reward
            state_tensor = tf(state).unsqueeze(0)
            action_tensor = tf(action_one_hot).unsqueeze(0)
            
            reward = dac.imitation_reward(state_tensor, action_tensor).item()
            G.edges[edge]['imitation_reward'] = reward
        
        # 归一化reward
        rewards = [G.edges[edge]['imitation_reward'] for edge in G.edges()]
        min_reward = min(rewards)
        max_reward = max(rewards)
        reward_range = max_reward - min_reward
        
        for edge in G.edges():
            raw_reward = G.edges[edge]['imitation_reward']
            normalized_reward = (raw_reward - min_reward) / reward_range if reward_range > 0 else 0
            G.edges[edge]['imitation_weight'] = normalized_reward
        
        print(f"边奖励计算完成，奖励范围: [{min_reward}, {max_reward}]")
        return G
    except Exception as e:
        print(f"计算边奖励出错: {e}")
        traceback.print_exc()
        raise

def mark_good_edges(G, dac):
    """根据sigma_coef标记"good"的边"""
    print("标记good边...")
    try:
        # 首先要设置经验奖励值
        dac.empirical_reward = {
            'gen': (0, 1)  # 假设的均值和标准差，根据实际情况调整
        }
        
        # 读取模型信息文件获取实际的值
        model_info_path = "models/dac_expert_8^2.pt_8^2_data-20008_epoch-3000/seed-0.txt"
        if os.path.exists(model_info_path):
            print(f"读取模型信息: {model_info_path}")
            with open(model_info_path, 'r') as f:
                lines = f.readlines()
                for line in lines:
                    if line.startswith("Gen reward:"):
                        parts = line.split(":")
                        if len(parts) > 1:
                            values = parts[1].strip().split("+/-")
                            if len(values) == 2:
                                mean = float(values[0].strip())
                                std = float(values[1].strip())
                                dac.empirical_reward['gen'] = (mean, std)
                                print(f"设置经验奖励: 均值={mean}, 标准差={std}")
        
        # 设置sigma系数
        sigma_coef = my_args.sigma_coef
        print(f"使用sigma_coef={sigma_coef}")
        
        # 计算每条边是否为"good"边
        good_count = 0
        for edge in G.edges():
            reward = G.edges[edge]['imitation_reward']
            threshold = dac.empirical_reward['gen'][0] - sigma_coef * dac.empirical_reward['gen'][1]
            is_good = reward > threshold
            G.edges[edge]['is_good'] = is_good
            if is_good:
                good_count += 1
        
        print(f"标记完成，共有 {good_count}/{len(G.edges())} 条良好边，阈值: {threshold}")
        return G
    except Exception as e:
        print(f"标记good边出错: {e}")
        traceback.print_exc()
        raise

def visualize_graph(G, save_path=f"pictures/dac_visualization_{my_args.dataType}.png", sigma_coef=5):
    """可视化DAC模型的四个子图，使用论文适用的格式"""
    print("绘制可视化图...")
    try:
        # 论文级别的图形设置
        plt.rcParams['figure.constrained_layout.use'] = True
        
        # 调整整体尺寸，用2x2布局，增加底部空间以放置标题
        fig = plt.figure(figsize=(9, 9))
        
        # 手动指定子图布局为2x2，留出更多底部空间放标题，并调整两列之间的间距
        ax1 = fig.add_axes([0.06, 0.58, 0.36, 0.38])   # 左上 - 专家数据频率
        ax2 = fig.add_axes([0.56, 0.58, 0.36, 0.38])   # 右上 - 模型边奖励
        ax3 = fig.add_axes([0.06, 0.12, 0.36, 0.38])   # 左下 - 可达Good边(单色)
        ax4 = fig.add_axes([0.56, 0.12, 0.36, 0.38])   # 右下 - 可达Good边(着色)
        axes = [ax1, ax2, ax3, ax4]
        
        # 设置学术风格的颜色方案
        forward_cmap = plt.cm.Reds  # 前向边的颜色映射
        
        # 创建自定义颜色映射，使得低值区域（0.2-0.5）有更好的区分度
        # 从浅绿色到深绿色，但在中间值区域使用更多变化
        custom_green_data = [
            (0.0, '#c7e9c0'),   # 浅绿色（进一步加深）- 0.0
            (0.2, '#a1d99b'),   # 淡绿色 - 0.2
            (0.3, '#74c476'),   # 中浅绿色
            (0.4, '#41ab5d'),   # 中绿色
            (0.5, '#238b45'),   # 深绿色 - 0.5
            (0.7, '#006d2c'),   # 更深的绿色
            (1.0, '#00441b')    # 最深的绿色 - 1.0
        ]
        backward_cmap = mcolors.LinearSegmentedColormap.from_list('custom_greens', custom_green_data)
        
        # 测试颜色映射，确保不同值能映射到不同颜色
        print("\n颜色映射测试：")
        test_values = [0.1, 0.2, 0.28, 0.3, 0.4, 0.5, 0.54, 0.7, 0.9]
        for val in test_values:
            rgb = backward_cmap(val)[:3]  # 获取RGB值(不含alpha通道)
            hex_color = mcolors.rgb2hex(rgb)
            print(f"概率值 {val:.2f} -> 颜色: {hex_color}")
        
        # 设置节点位置
        pos = {(i, j): (i, j) for i, j in G.nodes()}
        
        # 获取节点奖励值用于颜色映射 - 为奖励值为0.5的节点设置自定义颜色
        node_rewards = [G.nodes[node]['reward'] for node in G.nodes()]
        node_colors = []
        
        # 创建自定义颜色列表，使奖励为0.5的节点颜色更加明显
        for reward in node_rewards:
            if abs(reward - 0.5) < 1e-2:
                # 为0.5奖励的节点设置不同颜色 (比如更明亮的蓝色)
                node_colors.append('#3498db')  # 明亮的蓝色
            else:
                # 使用viridis色系中对应的颜色
                # 注意这里使用的是None，意味着这个节点将使用colormap
                node_colors.append(None)
        
        # 增加边的粗细 - 适合论文的线条粗细
        uniform_edge_width = 1.8
        
        # 确保所有子图都是正方形
        for ax in axes:
            ax.set_aspect('equal')
        
        # 1. 根据专家数据中边的出现次数着色 (左上)
        ax = axes[0]
        
        # 绘制所有节点，使用自定义颜色
        nodes = nx.draw_networkx_nodes(G, pos, node_color=node_rewards, cmap=plt.cm.viridis, 
                              node_size=120, ax=ax, edgecolors='black', linewidths=0.5)
        
        # 单独绘制奖励为0.5的节点
        medium_reward_nodes = [(i, j) for (i, j) in G.nodes() if abs(G.nodes[(i, j)]['reward'] - 0.5) < 1e-2]
        nx.draw_networkx_nodes(G, pos, nodelist=medium_reward_nodes, node_color='#3498db',
                              node_size=120, ax=ax, edgecolors='black', linewidths=0.5)
        
        # 边的颜色根据专家计数，应用幂变换提高小值的区分度
        edge_weights = [G.edges[edge]['expert_weight'] for edge in G.edges()]
        
        # 应用幂变换 (power=0.3可以增强小值区分度)
        transformed_weights = [weight ** 0.3 for weight in edge_weights]
        
        edges = nx.draw_networkx_edges(G, pos, edge_color=transformed_weights, width=uniform_edge_width, 
                             edge_cmap=plt.cm.plasma, ax=ax, arrowstyle='->', 
                             arrowsize=10, connectionstyle='arc3,rad=0.1')
        
        # 不设置标题，只设置坐标轴标签
        ax.set_xlim(-0.5, 7.5)
        ax.set_ylim(-0.5, 7.5)
        ax.set_xlabel("X Coordinate", fontsize=10)
        ax.set_ylabel("Y Coordinate", fontsize=10)
        ax.grid(True, linestyle='--', alpha=0.2)
        
        # 边颜色条 - 精简边框，调整位置
        cb_ax1 = fig.add_axes([0.44, 0.58, 0.01, 0.38])  # 专家数据颜色条
        # 更新颜色条，使用转换后的值范围
        norm = plt.Normalize(min(transformed_weights), max(transformed_weights))
        edge_sm = plt.cm.ScalarMappable(cmap=plt.cm.plasma, norm=norm)
        edge_sm.set_array([])
        edge_cbar = fig.colorbar(edge_sm, cax=cb_ax1)
        edge_cbar.set_label("Normalized edge frequency", fontsize=9)
        edge_cbar.outline.set_linewidth(0.5)
        
        # 2. 根据DAC模型计算的imitation reward着色 (右上)
        ax = axes[1]
        
        # 绘制所有节点，使用自定义颜色
        nodes = nx.draw_networkx_nodes(G, pos, node_color=node_rewards, cmap=plt.cm.viridis, 
                              node_size=120, ax=ax, edgecolors='black', linewidths=0.5)
        
        # 单独绘制奖励为0.5的节点
        nx.draw_networkx_nodes(G, pos, nodelist=medium_reward_nodes, node_color='#3498db',
                              node_size=120, ax=ax, edgecolors='black', linewidths=0.5)
        
        # 边的颜色根据imitation reward，但粗细统一
        edge_colors = [G.edges[edge]['imitation_weight'] for edge in G.edges()]
        
        edges = nx.draw_networkx_edges(G, pos, edge_color=edge_colors, width=uniform_edge_width, 
                             edge_cmap=plt.cm.Reds, ax=ax, arrowstyle='->', 
                             arrowsize=10, connectionstyle='arc3,rad=0.1')
        
        # 不设置标题，只设置坐标轴标签
        ax.set_xlim(-0.5, 7.5)
        ax.set_ylim(-0.5, 7.5)
        ax.set_xlabel("X Coordinate", fontsize=10)
        ax.set_ylabel("Y Coordinate", fontsize=10)
        ax.grid(True, linestyle='--', alpha=0.2)
        
        # 边颜色条 - 精简边框，调整位置
        cb_ax2 = fig.add_axes([0.94, 0.58, 0.01, 0.38])  # 模型奖励颜色条
        edge_sm = plt.cm.ScalarMappable(cmap=plt.cm.Reds, norm=plt.Normalize(0, 1))
        edge_sm.set_array([])
        edge_cbar = fig.colorbar(edge_sm, cax=cb_ax2)
        edge_cbar.set_label("Normalized edge reward", fontsize=9)
        edge_cbar.outline.set_linewidth(0.5)
        
        # 计算可达节点和good边
        reachable_nodes = {(0, 0)}
        good_subgraph = nx.DiGraph()
        good_subgraph.add_node((0, 0))
        
        # 识别所有的good边
        initial_good_edges = [(u, v) for u, v, d in G.edges(data=True) if d['is_good']]
        
        # 迭代添加good边，直到没有新的边被添加
        iteration = 0
        added_edges = 1  # 初始设为非零，以启动循环
        
        while added_edges > 0 and iteration < 100:  # 限制迭代次数
            added_edges = 0
            iteration += 1
            
            # 找出所有起点可达的good边
            reachable_good_edges = []
            for u, v in initial_good_edges:
                if u in reachable_nodes and v not in reachable_nodes:
                    reachable_good_edges.append((u, v))
            
            # 将这些边加入子图并更新可达节点
            for u, v in reachable_good_edges:
                if not good_subgraph.has_edge(u, v):
                    good_subgraph.add_edge(u, v)
                    reachable_nodes.add(v)
                    added_edges += 1
        
        # 基于最终的good子图，确定可达节点
        reachable_nodes = set(good_subgraph.nodes())
        
        # 只有起点在good子图中可达的边才保留为红色（如果是good边）
        reachable_good_edges = [(u, v) for u, v, d in G.edges(data=True) 
                              if d['is_good'] and u in reachable_nodes]
        
        # 所有其他边（可达节点的bad边和不可达节点的所有边）都是灰色
        reachable_bad_edges = [(u, v) for u, v, d in G.edges(data=True) 
                             if not d['is_good'] and u in reachable_nodes]
        
        unreachable_edges = [(u, v) for u, v in G.edges() 
                           if u not in reachable_nodes]
        
        # 所有灰色边
        bad_edges = reachable_bad_edges + unreachable_edges
        
        # 3. 修改：显示可达的good边 (左下)，使用统一的橙色
        ax = axes[2]
        
        # 绘制所有节点，使用自定义颜色
        nodes = nx.draw_networkx_nodes(G, pos, node_color=node_rewards, cmap=plt.cm.viridis, 
                              node_size=120, ax=ax, edgecolors='black', linewidths=0.5)
        
        # 单独绘制奖励为0.5的节点
        nx.draw_networkx_nodes(G, pos, nodelist=medium_reward_nodes, node_color='#3498db',
                              node_size=120, ax=ax, edgecolors='black', linewidths=0.5)
        
        print(f"可达Good边数量: {len(reachable_good_edges)}")
        print(f"不可达或非Good边数量: {len(bad_edges)}")
        
        # 绘制可达good边（橙色）和其他边（灰色）
        nx.draw_networkx_edges(G, pos, edgelist=reachable_good_edges, edge_color='#FF7F0E', 
                             width=uniform_edge_width, ax=ax, arrowstyle='->', 
                             arrowsize=10, connectionstyle='arc3,rad=0.1')
        
        # 保存第三幅图中绘制的边，用于第四幅图
        third_panel_edges = reachable_good_edges.copy()
        print(f"第三幅图中显示的边数量: {len(third_panel_edges)}")
        
        # 不设置标题，只设置坐标轴标签
        ax.set_xlim(-0.5, 7.5)
        ax.set_ylim(-0.5, 7.5)
        ax.set_xlabel("X Coordinate", fontsize=10)
        ax.set_ylabel("Y Coordinate", fontsize=10)
        ax.grid(True, linestyle='--', alpha=0.2)
        
        # 4. 修改：绘制backward policy (右下)
        ax = axes[3]
        
        # 绘制所有节点，使用自定义颜色
        nodes = nx.draw_networkx_nodes(G, pos, node_color=node_rewards, cmap=plt.cm.viridis, 
                              node_size=120, ax=ax, edgecolors='black', linewidths=0.5)
        
        # 单独绘制奖励为0.5的节点
        nx.draw_networkx_nodes(G, pos, nodelist=medium_reward_nodes, node_color='#3498db',
                              node_size=120, ax=ax, edgecolors='black', linewidths=0.5)
        
        # 计算每个节点的流量
        node_flows = defaultdict(float)
        edge_flows = defaultdict(float)  # 使用defaultdict来累加流量
        
        # 找出所有终止状态（奖励大于0的节点）
        # 修复：终止状态应该是奖励大于0的节点，不需要end标记
        terminal_states = [(i, j) for (i, j) in G.nodes() if G.nodes[(i, j)]['reward'] > 0]
        print(f"找到 {len(terminal_states)} 个终止状态: {terminal_states}")
        
        # 记录所有图三中的边
        all_third_panel_edges = set(third_panel_edges)
        processed_edges = set()
        
        print("\n图三中的边:")
        for edge in sorted(all_third_panel_edges):
            print(f"  原始边: {edge}")
        
        # 从终止状态开始，按照imitation reward的比例分配流量
        for terminal in terminal_states:
            print(f"\n处理终止节点 {terminal}:")
            # 为每个终止节点创建一个新的流量分配过程
            current_node_flows = defaultdict(float)
            current_node_flows[terminal] = G.nodes[terminal]['reward']  # 初始流量为节点的奖励值
            
            # 使用队列进行广度优先搜索
            queue = [terminal]
            
            while queue:
                current = queue.pop(0)
                current_flow = current_node_flows[current]
                
                # 找出所有指向当前节点的边（反向图中的出边），但只考虑图三中出现的边
                incoming_edges = [(v, u) for (u, v) in third_panel_edges if v == current]
                
                if incoming_edges:
                    print(f"  节点 {current} 的入边:")
                    # 计算所有入边的imitation reward总和
                    total_reward = sum(np.exp(G.edges[(u, v)]['imitation_reward']) for v, u in incoming_edges)
                    
                    # 按照imitation reward的比例分配流量
                    for v, u in incoming_edges:
                        reward = np.exp(G.edges[(u, v)]['imitation_reward'])  # 使用原始边的方向
                        flow = current_flow * (reward / total_reward)
                        edge_flows[(v, u)] += flow  # 累加流量
                        current_node_flows[u] += flow
                        processed_edges.add((u, v))  # 记录已处理的原始边
                        print(f"    边 {u}->{v} 的反向边 {v}->{u}: 流量={flow:.4f}, reward={reward:.4f}")
                        
                        if u not in queue:
                            queue.append(u)
            
            # 将当前终止节点的流量累加到总节点流量中
            for node, flow in current_node_flows.items():
                node_flows[node] += flow
        
        # 检查是否有未处理的边
        unprocessed_edges = all_third_panel_edges - processed_edges
        if unprocessed_edges:
            print(f"\n发现 {len(unprocessed_edges)} 条未处理的边:")
            for edge in sorted(unprocessed_edges):
                print(f"  未处理的边: {edge}")
        
        # 归一化流量值用于颜色映射
        if edge_flows:
            max_flow = max(edge_flows.values())
            min_flow = min(edge_flows.values())
            flow_range = max_flow - min_flow
            
            print("\n所有边的流量值:")
            for edge, flow in sorted(edge_flows.items()):
                print(f"  边 {edge}: 流量={flow:.4f}")
            
            # 创建反向边列表和颜色
            backward_edges = []
            backward_colors = []
            
            for edge, flow in edge_flows.items():
                backward_edges.append(edge)
                # 归一化流量值
                normalized_flow = (flow - min_flow) / flow_range if flow_range > 0 else 0
                backward_colors.append(normalized_flow)
            
            print(f"\n要绘制的反向边数量: {len(backward_edges)}")
            
            # 绘制反向边
            nx.draw_networkx_edges(G, pos, edgelist=backward_edges, 
                                 edge_color=backward_colors, width=uniform_edge_width, 
                                 edge_cmap=backward_cmap, ax=ax, arrowstyle='->', 
                                 arrowsize=10, connectionstyle='arc3,rad=0.1')
            
            # 边颜色条 - 精简边框，调整位置
            cb_ax5 = fig.add_axes([0.94, 0.12, 0.01, 0.38])  # 右下子图边的颜色条
            edge_sm = plt.cm.ScalarMappable(cmap=backward_cmap, norm=plt.Normalize(0, 1))
            edge_sm.set_array([])
            edge_cbar = fig.colorbar(edge_sm, cax=cb_ax5)
            edge_cbar.set_label("Backward sampling prop.", fontsize=9)
            edge_cbar.outline.set_linewidth(0.5)
            
            # 在colorbar上添加更多刻度，显示归一化后的值
            edge_cbar.set_ticks(np.linspace(0, 1, 5))
            edge_cbar.set_ticklabels([f"{x:.2f}" for x in np.linspace(0, 1, 5)])
        
        # 不设置标题，只设置坐标轴标签
        ax.set_xlim(-0.5, 7.5)
        ax.set_ylim(-0.5, 7.5)
        ax.set_xlabel("X Coordinate", fontsize=10)
        ax.set_ylabel("Y Coordinate", fontsize=10)
        ax.grid(True, linestyle='--', alpha=0.2)
        
        # 修改第四幅图的标题
        captions = [
            "(a) Data edge frequency", 
            "(b) Learned edge rewards", 
            "(c) Pruned DAG", 
            "(d) Backward sampling"
        ]
        
        # 在每个子图下方添加标题，居中对齐
        for i, ax in enumerate(axes):
            pos = ax.get_position()
            x_center = pos.x0 + pos.width/2
            y_pos = pos.y0 - 0.05  # 增加与x轴的距离
            fig.text(x_center, y_pos, captions[i], fontsize=11, ha='center')
        
        # 同时保存PDF和PNG版本
        print(f"保存图片到: {save_path}")
        
        # 先保存PDF格式
        pdf_path = save_path.replace('.png', '.pdf')
        
        # 使用PdfPages确保正确保存多子图PDF
        with PdfPages(pdf_path) as pdf:
            pdf.savefig(fig, bbox_inches='tight')
        
        # 然后保存PNG格式
        plt.savefig(save_path, dpi=600, bbox_inches='tight')
        plt.close(fig)
        
        print(f"可视化完成，图片已保存到 {save_path} 和 {pdf_path}")
    except Exception as e:
        print(f"可视化出错: {e}")
        traceback.print_exc()
        raise

def calculate_predicted_node_rewards(G, dac, horizon, ndim=2):
    """计算每个节点的预测奖励值（使用终止动作的imitation reward）"""
    print("计算预测节点奖励...")
    try:
        # 为每个节点计算预测奖励值
        for node in G.nodes():
            i, j = node
            
            # 根据节点位置决定不同的计算方式
            if j == horizon - 1 or i == horizon - 1:  # 最上沿或最右沿的节点
                # 找到前一个状态和对应的动作
                prev_node = None
                action = None
                
                if j == horizon - 1 and i < horizon - 1:  # 最上沿但不是右上角
                    # 使用下方节点的向上动作
                    prev_node = (i, j-1)
                    action = 1  # 向上动作
                elif i == horizon - 1 and j < horizon - 1:  # 最右沿但不是右上角
                    # 使用左侧节点的向右动作
                    prev_node = (i-1, j)
                    action = 0  # 向右动作
                elif i == horizon - 1 and j == horizon - 1:  # 右上角节点
                    # 可以选择下方或左侧节点，这里选择左侧节点
                    prev_node = (i-1, j)
                    action = 0  # 向右动作
                
                if prev_node is not None:
                    # 创建前一个状态表示
                    prev_state = torch.zeros(ndim * horizon)
                    prev_state[0 * horizon + prev_node[0]] = 1
                    prev_state[1 * horizon + prev_node[1]] = 1
                    
                    # 创建动作的one-hot表示
                    action_one_hot = torch.zeros(ndim + 1)  # ndim维动作+停止动作
                    action_one_hot[action] = 1  # 设置相应的动作
                    
                    # 计算imitation reward
                    state_tensor = tf(prev_state).unsqueeze(0)
                    action_tensor = tf(action_one_hot).unsqueeze(0)
                    
                    reward = dac.imitation_reward(state_tensor, action_tensor).item()
                    # 应用exp()操作得到预测奖励
                    predicted_reward = np.exp(reward)
                    G.nodes[node]['predicted_reward'] = predicted_reward
                else:
                    # 如果找不到前一个状态（理论上不应该发生），使用默认计算方法
                    # 创建状态表示
                    state = torch.zeros(ndim * horizon)
                    state[0 * horizon + i] = 1
                    state[1 * horizon + j] = 1
                    
                    # 创建终止动作的one-hot表示
                    action_one_hot = torch.zeros(ndim + 1)  # ndim维动作+停止动作
                    action_one_hot[ndim] = 1  # 设置终止动作
                    
                    # 计算imitation reward
                    state_tensor = tf(state).unsqueeze(0)
                    action_tensor = tf(action_one_hot).unsqueeze(0)
                    
                    reward = dac.imitation_reward(state_tensor, action_tensor).item()
                    # 应用exp()操作得到预测奖励
                    predicted_reward = np.exp(reward)
                    G.nodes[node]['predicted_reward'] = predicted_reward
            else:
                # 对于其他节点，使用原来的计算方法（终止动作）
                # 创建状态表示
                state = torch.zeros(ndim * horizon)
                state[0 * horizon + i] = 1
                state[1 * horizon + j] = 1
                
                # 创建终止动作的one-hot表示（最后一个动作索引为ndim）
                action_one_hot = torch.zeros(ndim + 1)  # ndim维动作+停止动作
                action_one_hot[ndim] = 1  # 设置终止动作
                
                # 计算imitation reward
                state_tensor = tf(state).unsqueeze(0)
                action_tensor = tf(action_one_hot).unsqueeze(0)
                
                reward = dac.imitation_reward(state_tensor, action_tensor).item()
                # 应用exp()操作得到预测奖励
                predicted_reward = np.exp(reward)
                G.nodes[node]['predicted_reward'] = predicted_reward
        
        # 收集所有节点的预测奖励值
        predicted_rewards = [G.nodes[node]['predicted_reward'] for node in G.nodes()]
        true_rewards = [G.nodes[node]['reward'] for node in G.nodes()]
        
        # 归一化预测奖励值
        min_pred = min(predicted_rewards)
        max_pred = max(predicted_rewards)
        pred_range = max_pred - min_pred
        
        # 归一化真实奖励值
        min_true = min(true_rewards)
        max_true = max(true_rewards)
        true_range = max_true - min_true
        
        for node in G.nodes():
            # 归一化预测奖励
            raw_pred = G.nodes[node]['predicted_reward']
            norm_pred = (raw_pred - min_pred) / pred_range if pred_range > 0 else 0
            G.nodes[node]['normalized_predicted_reward'] = norm_pred
            
            # 归一化真实奖励
            raw_true = G.nodes[node]['reward']
            norm_true = (raw_true - min_true) / true_range if true_range > 0 else 0
            G.nodes[node]['normalized_true_reward'] = norm_true
        
        print(f"节点预测奖励计算完成，预测奖励范围: [{min_pred}, {max_pred}]")
        print(f"真实奖励范围: [{min_true}, {max_true}]")
        return G
    except Exception as e:
        print(f"计算预测节点奖励出错: {e}")
        traceback.print_exc()
        raise

def visualize_node_rewards(G, save_path="pictures/predict_reward.png"):
    """可视化节点的真实奖励和预测奖励，按照论文格式要求"""
    print("绘制节点奖励对比图...")
    try:
        # 创建图表 - 1x3布局，增加高度以容纳下方标题
        fig = plt.figure(figsize=(10, 4.5))
        
        # 使用gridspec确保所有子图大小一致
        gs = fig.add_gridspec(nrows=1, ncols=3, wspace=0.2)
        
        # 手动创建定位一致的三个子图
        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1])
        ax3 = fig.add_subplot(gs[0, 2])
        axes = [ax1, ax2, ax3]
        
        # 提取节点坐标和奖励值
        xs = []
        ys = []
        true_rewards_raw = []
        predicted_rewards_raw = []
        
        for node in G.nodes():
            i, j = node
            xs.append(i)
            ys.append(j)
            true_rewards_raw.append(G.nodes[node]['reward'])
            predicted_rewards_raw.append(G.nodes[node]['predicted_reward'])
        
        # 创建网格
        horizon = max(xs) + 1  # 假设网格是正方形的
        grid_true = np.zeros((horizon, horizon))
        grid_pred = np.zeros((horizon, horizon))
        
        # 创建字典来保存每个真实奖励值的预测奖励
        rewards_dict = {2.5: [], 0.5: [], 1e-3: []}
        
        for idx, (i, j) in enumerate(zip(xs, ys)):
            true_reward = true_rewards_raw[idx]
            pred_reward = predicted_rewards_raw[idx]
            
            # 根据真实奖励值分类
            if abs(true_reward - 2.5) < 1e-2:
                rewards_dict[2.5].append(pred_reward)
            elif abs(true_reward - 0.5) < 1e-2:
                rewards_dict[0.5].append(pred_reward)
            else:
                rewards_dict[1e-3].append(pred_reward)
            
            # 填充网格，使用原始奖励值
            grid_true[j, i] = true_reward
            grid_pred[j, i] = pred_reward
        
        # 左图：真实奖励
        vmin1 = 0
        vmax1 = 2.6
        
        im1 = axes[0].imshow(grid_true, cmap=plt.cm.viridis, 
                        interpolation='nearest', origin='lower',
                        vmin=vmin1, vmax=vmax1)
        # 不设置标题，只设置坐标轴标签
        axes[0].set_xlabel("X Coordinate", fontsize=10)
        axes[0].set_ylabel("Y Coordinate", fontsize=10)
        axes[0].set_xticks(range(0, horizon, 2))
        axes[0].set_yticks(range(0, horizon, 2))
        axes[0].grid(False)
        
        # 添加颜色条
        cbar1 = fig.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)
        cbar1.set_label("True Reward", fontsize=9)
        cbar1.outline.set_linewidth(0.5)
        
        # 中图：预测奖励值
        vmin2 = 0
        vmax2 = max(predicted_rewards_raw) * 1.1
        
        im2 = axes[1].imshow(grid_pred, cmap=plt.cm.viridis, 
                        interpolation='nearest', origin='lower',
                        vmin=vmin2, vmax=vmax2)
        # 不设置标题，只设置坐标轴标签
        axes[1].set_xlabel("X Coordinate", fontsize=10)
        axes[1].set_ylabel("Y Coordinate", fontsize=10)
        axes[1].set_xticks(range(0, horizon, 2))
        axes[1].set_yticks(range(0, horizon, 2))
        axes[1].grid(False)
        
        # 添加颜色条
        cbar2 = fig.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
        cbar2.set_label("Predicted Reward", fontsize=9)
        cbar2.outline.set_linewidth(0.5)
        
        # 第三个子图 - 错误条图及线性拟合
        # 对于每个真实奖励值，计算平均预测奖励和标准差
        reward_values = [1e-3, 0.5, 2.5]
        log_reward_values = [np.log(r) for r in reward_values]
        
        means = []
        stds = []
        all_true_log = []
        all_pred_log = []
        
        for r in reward_values:
            if rewards_dict[r]:
                # 收集所有数据点用于线性拟合
                log_r = np.log(r)
                # 对预测奖励取对数
                log_preds = [np.log(p) for p in rewards_dict[r]]
                means.append(np.mean(log_preds))
                stds.append(np.std(log_preds))
                
                all_true_log.extend([log_r] * len(rewards_dict[r]))
                all_pred_log.extend(log_preds)
            else:
                means.append(0)
                stds.append(0)
        
        # 线性拟合
        print("执行线性拟合...")
        if len(all_true_log) > 1:  # 确保有足够的数据点进行拟合
            slope, intercept = np.polyfit(all_true_log, all_pred_log, 1)
            print(f"拟合结果: log(pred) = {slope:.4f} * log(true) + {intercept:.4f}")
            
            # 创建拟合线的x和y值
            fit_x = np.array([min(all_true_log), max(all_true_log)])
            fit_y = slope * fit_x + intercept
        else:
            print("没有足够的数据点进行拟合")
            slope, intercept = 1, 0
            fit_x = fit_y = np.array([0, 0])  # 空的拟合线
        
        # 绘制错误条图
        axes[2].errorbar(log_reward_values, means, yerr=stds, fmt='o', capsize=5, 
                    capthick=1.5, ecolor='#404040', markerfacecolor='#1f77b4', markersize=7)
        
        # 添加拟合线，移除图例
        if len(all_true_log) > 1:
            axes[2].plot(fit_x, fit_y, 'r-', linewidth=1.5)
        
        # 不设置标题，只设置坐标轴标签
        axes[2].set_xlabel("log(True Reward)", fontsize=10)
        axes[2].set_ylabel("log(Predicted Reward)", fontsize=10)
        axes[2].grid(True, linestyle='--', alpha=0.5, linewidth=0.5)
        
        # 添加水平和垂直参考线
        axes[2].axhline(y=0, color='#cccccc', linestyle='--', alpha=0.5, linewidth=0.8)
        for i, x in enumerate(log_reward_values):
            if i > 0:  # 不为最小值绘制参考线
                axes[2].axvline(x=x, color='#dddddd', linestyle='-', alpha=0.3, linewidth=0.8)
        
        # 添加真实奖励值的标签
        for i, r in enumerate(reward_values):
            if r > 0.01:  # 只标记较大的值
                axes[2].annotate(f"{r:.1f}", xy=(log_reward_values[i], means[i]), 
                            xytext=(3, 3), textcoords='offset points', fontsize=8)
        
        # 在子图下方添加标题
        captions = [
            "(a) True Node Rewards", 
            "(b) Predicted Node Rewards", 
            "(c) Reward Prediction Linear Fit"
        ]
        
        # 获取子图位置并添加标题在下方（居中）
        for i, ax in enumerate(axes):
            # 获取子图位置
            pos = ax.get_position()
            # 在子图下方添加标题文字
            x_center = pos.x0 + pos.width/2
            y_pos = pos.y0 - 0.1  # 确保不与x轴标签重叠
            fig.text(x_center, y_pos, captions[i], fontsize=11, ha='center')
        
        # 移除总标题
        
        # 保存图表 - 先保存PDF，再保存PNG
        print(f"保存节点奖励图到: {save_path}")
        pdf_path = save_path.replace('.png', '.pdf')
        
        # 使用PdfPages确保正确保存复杂PDF
        with PdfPages(pdf_path) as pdf:
            pdf.savefig(fig, bbox_inches='tight')
            
        plt.savefig(save_path, dpi=600, bbox_inches='tight')
        plt.close(fig)
        
        print(f"节点奖励对比图完成，图片已保存到 {save_path} 和 {pdf_path}")
    except Exception as e:
        print(f"绘制节点奖励图出错: {e}")
        traceback.print_exc()
        raise

def main():
    try:
        env, expert_data, dac = setup()
        
        # 构建图
        G = build_graph(env.horizon, env.true_density())
        
        # 统计专家数据中边的出现次数
        G = count_expert_edges(G, expert_data, env.horizon)
        
        # 计算DAC模型的imitation reward
        G = calculate_edge_rewards(G, dac, env.horizon)
        
        # 标记"good"的边
        G = mark_good_edges(G, dac)
        
        # 可视化
        visualize_graph(G, sigma_coef=dac.sigma_coef)
        
        # 计算并可视化节点奖励
        G = calculate_predicted_node_rewards(G, dac, env.horizon)
        visualize_node_rewards(G)
        
        print("程序执行完成")
    except Exception as e:
        print(f"主程序出错: {e}")
        traceback.print_exc()
        raise

if __name__ == "__main__":
    main() 
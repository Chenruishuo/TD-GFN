"""
WandB 批量下载脚本（支持参数过滤）

功能：
- 根据config中的参数筛选运行（如 seed=0）
- 批量下载符合条件的全部运行数据
- 自动保存config/summary到独立文件夹

用法示例：
python download_wandb_filter.py \
    --entity=my-team \
    --project=mnist \
    --filter_key=seed \
    --filter_value=0 \
    --output_dir=./seed0_runs
"""

import argparse
import json
import os
import wandb
from tqdm import tqdm  # 进度条支持
import pandas as pd
import fnmatch

def download_batch(args):
    api = wandb.Api()
    
    # 构建过滤条件
    filters = {"config.replay_size": args.replay_size,
            "config.dataType": args.dataType,
            "config.method": args.method,
            # "config.sigma_coef": args.sigma_coef,
            "config.seed": args.seed}
    
    real_filters = {"config.replay_size": args.replay_size,
            "config.dataType": args.dataType,
            # "config.method": args.method,
            # "config.seed": args.seed
            }
    
    try:
        # 获取符合条件的所有运行
        runs = api.runs(
            path=f"{args.entity}/{args.project}",
            filters=real_filters,
            order="-created_at"  # 按创建时间倒序
        )
        
        if len(runs)<=0:
            raise ValueError(f"找到 {len(runs)} 个符合条件的运行，请检查筛选参数")
        
        # 创建总输出目录
        os.makedirs(args.output_dir, exist_ok=True)
        
        # 批量下载
        success_count = 0
        for run in tqdm(runs, desc="下载进度"):
            try:
                output=''
                for key, value in filters.items():
                    key = key.split(".")[-1]  # 只保留config的最后一部分
                    if key == "seed":
                        output += f"{key}-{run.config[key]}"
                    else:
                        output += f"{key}-{run.config[key]}/"
                run_dir = os.path.join(args.output_dir, output)
                os.makedirs(run_dir, exist_ok=True)
                
                print(f"\n提取指标数据: {run_dir}")
                
                # 获取所有历史记录
                history = run.scan_history()
                metrics_data = []
                
                # 筛选需要的字段（支持通配符）
                target_fields = ["train/states_visited", 
                                 "train/num_modes_found", 
                                 "eval/empirical_L1_distance"]
                
                # 提取数据
                for entry in history:
                    filtered = {k: v for k, v in entry.items() if k in target_fields}
                    if filtered:
                        metrics_data.append(filtered)
                
                    os.makedirs(run_dir, exist_ok=True)
                    
                    df = pd.DataFrame(metrics_data)
                    df.to_csv(os.path.join(run_dir, "metrics.csv"), index=False)
                    # print(f"✅ 保存 {len(df)} 条指标记录")
                
                # # 保存元数据
                # with open(os.path.join(run_dir, "config.json"), "w") as f:
                #     json.dump(run.config, f, indent=2)
                
                # with open(os.path.join(run_dir, "summary.json"), "w") as f:
                #     json.dump(run.summary._json_dict, f, indent=2)
                
                success_count += 1
            except Exception as e:
                print(f"\n❌ 下载失败 {run.id}")
                continue
                
        print(f"\n✅ 完成！成功下载 {success_count}/{len(runs)} 个运行")
        
    except wandb.errors.CommError as e:
        print(f"❌ 连接错误: {str(e)}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="批量下载WandB运行")
    parser.add_argument("--entity", default='rayshuochen-tsinghua-university', help="用户名/团队名")
    parser.add_argument("--project", default='offline-hypergrid-clamped', help="项目名称")
    parser.add_argument("--replay_size", type=int, default=0)
    parser.add_argument("--dataType", default='expert.pt', type=str)
    parser.add_argument("--method", default='online-origin', type=str)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output_dir", default="exp_data", help="输出目录")
    parser.add_argument("--sigma_coef", type=int, default=7)

    args = parser.parse_args()
    
    download_batch(args)
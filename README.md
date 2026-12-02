# IGAT-HRL 复现 · S62.46%

单根因和多根因使用同一份模型。分数先在事件内平均，再按事件平均。

| 正式指标 | 结果 |
| --- | --- |
| 单根因 Top1 / Top3 / Top5 | 62.46% / 77.06% / 80.71% |
| 多根因 RE@3 / RE@5 / RE@10 | 43.18% / 60.62% / 80.16% |

多根因 RE@k 要求前 k 个不同服务覆盖全部真实根因服务。训练使用 61 个单根因事件、604 点。
单根因测试为 42 个事件、440 点，多根因测试为 129 个事件、1290 点。

## 代码入口

- `para.py` — 服务、指标、调用图、路径和训练参数
- `data_utils.py` — 标签校验、二值报警、基线标准化、缓存及末尾补排
- `more_signal.py` — IGAT 干预传播网络
- `RL_brain_dqn.py` — 指标和服务两个 Q 网络、Double-DQN、目标网络与回放
- `IGAT-Train.py` — IGAT 完整训练入口
- `HRL.py` — IPE 环境、奖励、DQN 训练、冻结预测、评分与核验
- `requirements.txt` — Python 依赖

## 数据与结果

- `models/igat_full61.pt` — Adam 19 轮、L-BFGS 200 步的 IGAT
- `models/hrl_alpha0p2.pt` — 同一份指标和服务 DQN 权重及目标网络
- `data/event_label_mapping.csv` — 权威事件标签快照
- `data/cold_start.npz` — 冷启动基线和阈值
- `data/train.npz` — 单根因训练缓存
- `data/test_single.npz` — 单根因测试缓存
- `data/test_multi.npz` — 多根因测试缓存
- `data/historical_threshold.npz` — 式（8）阈值，41 个直接校准和 83 个借用位置
- `data/normal_deviation_floor.npz` — 原 MAD3/MEM6 阈值的 q90 下限
- `results/S_predictions.jsonl` — 单根因逐窗口预测、操作轨迹与排名
- `results/M_predictions.jsonl` — 多根因逐窗口预测、操作轨迹与排名
- `results/single_summary.json` — 单根因评分汇总
- `results/multi_summary.json` — 多根因评分汇总
- `results/training_history.json` — 双 DQN 训练记录
- `results/igat_training_history.json` — IGAT 训练记录
- `results/parameters.json` — 实际训练配置
- `results/verification.json` — 来源、文件哈希和重放核验

## 关键配置

64×52 二值状态，IGAT 输入 104、输出 52，lambda 5，原 BCE 和 IPE。
有式（8）阈值的位置使用对应值，其余位置使用 MAD3/MEM6 和 q90 下限。
DQN 使用 seed 42、25 轮、4719 次更新、学习率 0.001、gamma 0.1 和权重衰减 0.0001。
指标、服务梯度裁剪均为 5，目标网络每 200 次更新同步，单窗口最多 10 次干预。
回放容量 5000、预热 1000、每批 64 条，首步配额 32 条。
指标错配惩罚为 10，恢复量系数为 0.1。hrl_alpha0p2.pt 沿用历史文件命名。

## 运行方法

下载本分支后，进入仓库根目录安装依赖。

```text
python -m pip install -r requirements.txt
```

下载 [metrics_unlabel.zip](https://github.com/fuluo0515/IGAT-HRLreproduce/releases/download/s62.46-eq8-q90-v1/metrics_unlabel.zip)，将其中的 metrics_unlabel.csv 解压到根目录的 data/。完整核验、正式预测和缓存重建使用该 CSV。

解压后的 CSV SHA-256 为 981be4669fc8268ed5d5b5c77c7d32f7e89d70ce85ef2e2b9d4e6e2453c51f97。

在根目录运行下列命令。新输出使用尚不存在的路径。

```text
python HRL.py --mode verify
python HRL.py --mode verify --replay-dir runs/S62_replay
python HRL.py --mode predict --kind S --output runs/S62_predictions/S_predictions.jsonl
python HRL.py --mode predict --kind M --output runs/S62_predictions/M_predictions.jsonl
python HRL.py --mode evaluate --kind S --predictions results/S_predictions.jsonl
python HRL.py --mode evaluate --kind M --predictions results/M_predictions.jsonl
python IGAT-Train.py --output runs/S62_retrain/igat_full61.pt
python HRL.py --mode train --run-dir runs/S62_retrain/DQN
python data_utils.py --output-dir runs/S62_rebuilt_data --verify-against data
```

将新训的 IGAT 用于 DQN 训练与预测时，在相应命令里用 --igat 指定同一个权重文件。新训 DQN 输出为训练目录下的 final.pt，预测时可用 --policy 指定。

仅复算包内预测分数时，直接运行上面的两条 evaluate 命令。para.py 中的数据路径相对于本目录配置，事件标签使用 data/event_label_mapping.csv。

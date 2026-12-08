# IGAT-HRL 复现 · S57.30%（严格时间阈值）

旧 TrainTicket 数据集的严格检测历史时序版本。单根因和多根因使用同一份模型。

| 正式指标 | 场均结果 | 逐行结果 |
| --- | --- | --- |
| 单根因 Top1 / Top3 / Top5 | 57.30% / 67.46% / 71.98% | 55.91% / 67.27% / 72.05% |
| 多根因 RE@3 / RE@5 / RE@10 | 37.44% / 53.64% / 78.06% | 37.44% / 53.64% / 78.06% |

场均先在事件内平均，再对事件等权平均；逐行结果直接平均全部窗口。多根因 RE@k 要求前 k 个不同服务覆盖全部真实根因服务，不给部分命中分。

训练使用 61 个单根因事件、604 行；单根因测试为 42 个事件、440 行，多根因测试为 129 个事件、1290 行。训练和测试均沿用原事件划分。

## 代码入口

- `para.py` — 组件、指标、调用图、相对路径和全部训练参数
- `data_utils.py` — 标签与文件校验、严格时序检测快照读取、标准化、样本缓存及末尾补排
- `more_signal.py` — IGAT 干预传播网络
- `RL_brain_dqn.py` — 两个 Q 网络、Double-DQN、目标网络与联合回放
- `IGAT-Train.py` — IGAT 完整训练入口
- `HRL.py` — IPE 环境、奖励、DQN 训练、冻结预测、评分与核验
- `requirements.txt` — Python 依赖

## 数据与结果

- `models/igat_full61.pt` — 本版 IGAT 权重，Adam 19 轮、L-BFGS 200 步
- `models/hrl_alpha0p2.pt` — 本版指标与服务 DQN、目标网络权重；文件名沿用历史约定
- `data/event_label_mapping.csv` — 权威事件标签快照
- `data/cold_start.npz` — 冷启动正常基线和阈值
- `data/train.npz` — 单根因训练缓存
- `data/test_single.npz` — 单根因测试缓存
- `data/test_multi.npz` — 多根因测试缓存
- `data/causal_detector.npz` — 2334 个训练/测试窗口各自的基线 B、阈值、0/1 报警 Y 与阈值来源
- `data/historical_threshold.npz`、`data/normal_deviation_floor.npz` — 原校准配置和来源兼容文件；不把其中最终拟合值用于本版逐时报警
- `results/S_predictions.jsonl`、`M_predictions.jsonl` — 逐窗口动作、轨迹、排名与评分标签
- `results/single_summary.json`、`multi_summary.json` — 正式评分汇总，包含场均与逐行口径
- `results/training_history.json`、`igat_training_history.json` — DQN 与 IGAT 训练记录
- `results/parameters.json` — 本版实际训练配置
- `results/verification.json` — 文件哈希、来源、严格历史规则与重放核验

## 检测与训练配置

正常基线取当前窗口之前最近 30 条正常记录的中位数；冷启动数据仅在其采集结束后可用。q90 只累计当时已经到达的训练侧正常校准残差。式（8）及借用阈值只使用当时已经结束、模拟确认的训练故障历史；正式测试故障不参与阈值校准。没有历史证据时，以局部 MAD 与当时 q90 的最大值兜底，内存 MAD 系数为 6，其余为 3；原方向规则与零 MAD 回退保留。

`causal_detector.npz` 是以上过程按时间重放得到的逐窗口快照，不是所有时刻共用的一张最终阈值表。`data_utils.py` 的缓存重建复用这些快照，不从原始 CSV 重新拟合阈值，也不支持未收录的新时间点。

这里的严格性指检测器历史的可用时间。正常窗口身份和已处理 CSV 沿用，训练标签在事件结束时可用是一项模拟约定；模型仍按原划分离线训练，不代表端到端在线学习。

64×52 二值状态，IGAT 输入 104、输出 52，lambda 5，原 BCE 和 IPE。DQN 使用 seed 42、25 轮、4719 次更新、学习率 0.001、gamma 0.1、权重衰减 0.0001；两 Agent 梯度裁剪均为 5，目标网络每 200 次更新同步，每个窗口最多 10 次干预。回放容量 5000、预热 1000、批量 64、首步配额 32。

保留额外正确服务奖励 **10**；服务根因对奖励 **5**，指标根因对奖励 **0.1**，指标错配惩罚 **10**，指标匹配奖励 0.5；成本、恢复量及 R² 系数均为 0.1。本版不包含后来取消额外服务奖励、调整根因对奖金或错误惩罚的实验。

## 运行方法

在仓库根目录安装依赖：

```text
python -m pip install -r requirements.txt
```

已有快照和权重随仓库提供。仅复算包内预测分数、训练 IGAT 或训练 DQN，不需要下载原始 CSV。

```text
python HRL.py --mode evaluate --kind S --predictions results/S_predictions.jsonl
python HRL.py --mode evaluate --kind M --predictions results/M_predictions.jsonl
python IGAT-Train.py --output runs/S57_retrain/igat_full61.pt
python HRL.py --mode train --run-dir runs/S57_retrain/DQN
```

完整核验、重新预测及样本缓存重建需要 CSV。下载 [metrics_unlabel.zip](https://github.com/fuluo0515/IGAT-HRLreproduce/releases/download/s62.46-eq8-q90-v1/metrics_unlabel.zip)，将其中的 `metrics_unlabel.csv` 解压到 `data/`。此 Release 提供两版共用的原始指标 CSV；其名称不代表本仓库使用旧版最终历史阈值。

CSV SHA-256：`981be4669fc8268ed5d5b5c77c7d32f7e89d70ce85ef2e2b9d4e6e2453c51f97`。

```text
python HRL.py --mode verify
python HRL.py --mode verify --replay-dir runs/S57_replay
python HRL.py --mode predict --kind S --output runs/S57_predictions/S_predictions.jsonl
python HRL.py --mode predict --kind M --output runs/S57_predictions/M_predictions.jsonl
python data_utils.py --output-dir runs/S57_rebuilt_data --verify-against data
```

新输出须使用尚不存在的路径。使用新训 IGAT 时，DQN 训练和预测都需通过 `--igat` 指定同一份权重；新训 DQN 输出为训练目录下的 `final.pt`，预测时通过 `--policy` 指定。

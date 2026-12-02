# IGAT-HRL 复现 · S62.46%

本版本使用式（8）校准部分异常阈值，其余位置使用原 MAD3/MEM6 与 q90 下限。两套正式测试使用同一份 IGAT 和双 DQN 权重。

| 正式测试 | Top1 | Top3 | Top5 | RE@3 | RE@5 | RE@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 单根因 | 62.46% | 77.06% | 80.71% | — | — | — |
| 多根因 | — | — | — | 43.18% | 60.62% | 80.16% |

以上为事件宏平均。多根因 RE@k 要求前 k 个不同服务覆盖全部真实根因。训练包含 61 个单根因事件、604 个窗口。正式单根因测试为 42 个事件、440 个窗口，多根因测试为 129 个事件、1,290 个窗口。

## 文件

| 路径 | 内容 |
| --- | --- |
| `para.py` | 服务、指标、调用图、数据路径和训练参数 |
| `data_utils.py` | 标签校验、异常检测、缓存、标准化和末尾补排 |
| `more_signal.py` | IGAT 干预传播网络 |
| `IGAT-Train.py` | IGAT 训练入口 |
| `RL_brain_dqn.py` | 指标与服务 Q 网络、Double-DQN 和回放 |
| `HRL.py` | IPE、奖励、双 DQN 训练、预测、评分和核验 |
| `models/` | IGAT 和双 DQN 权重 |
| `data/` | 事件标签、训练与测试快照、冷启动、式（8）和 q90 阈值 |
| `results/` | 逐窗口预测、分数汇总、参数、训练记录和核验清单 |

权重来自 Adam 19 轮、L-BFGS 200 步的 IGAT，以及 seed 42、25 轮、4719 次更新的双 DQN。DQN 学习率为 0.001，权重衰减为 0.0001，两个 Agent 的梯度裁剪均为 5，错指标扣分为 10。`hrl_alpha0p2.pt` 沿用历史文件名，实际异常恢复奖励系数为 0.1。完整参数见 [parameters.json](results/parameters.json)。

## 复现正式结果

从仓库根目录进入 `S62.46/`，先安装依赖。

```text
cd S62.46
python -m pip install -r requirements.txt
```

下载 [metrics_unlabel.zip](https://github.com/fuluo0515/IGAT-HRLreproduce/releases/download/s62.46-eq8-q90-v1/metrics_unlabel.zip)，把其中的 `metrics_unlabel.csv` 解压到 `data/`。预测用 CSV 取得时间戳和末尾补排所需的原始指标值。输入校验使用解压后的 CSV SHA-256 `981be4669fc8268ed5d5b5c77c7d32f7e89d70ce85ef2e2b9d4e6e2453c51f97`。

```text
python HRL.py --mode verify --replay-dir ../runs/s62_replay
```

这条命令使用发布的权重重跑单、多根因预测，并逐条核对排名、轨迹及汇总。新输出目录须不存在。如果只想用现成预测复算分数，直接执行下面的命令即可，这两条评分命令使用包内事件标签。

```text
python HRL.py --mode evaluate --kind S --predictions results/S_predictions.jsonl
python HRL.py --mode evaluate --kind M --predictions results/M_predictions.jsonl
```

## 重新训练或重建数据

```text
python IGAT-Train.py --output ../runs/s62_igat/igat_full61.pt
python HRL.py --mode train --run-dir ../runs/s62_dqn
python data_utils.py --output-dir ../runs/s62_cache --verify-against data
```

如需用新训 IGAT 训练或预测，使用 `--igat` 指向该权重。新训 DQN 的文件为训练目录下的 `final.pt`，预测时可通过 `--policy` 指定。

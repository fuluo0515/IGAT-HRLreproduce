# IGAT-HRL TrainTicket 复现

本目录整理了两个本地配方。M37 使用均匀回放，S53 使用首步分层回放，两者的奖励配置也不同。两版共用同一份 IGAT 和二值检测输入。每个配方都能评估单根因和多根因。

|对应版本 | 单根因 Top1 | 多根因 RE@3 |
|---|---|---|
|M37.29% | 41.27% | 37.29% |
|S53.41% | 53.41% | 28.22% |

结果按事件宏平均。多根因 RE@3 要求前三个不同服务包含所有真实根因。以上为本地测试结果。

## 代码文件

| 文件 | 作用 |
|---|---|
| `run.py` | 选择配方和运行入口 |
| `para_M37.py`、`para_S53.py` | 组件、指标、调用图、数据路径和训练参数 |
| `data_utils.py` | 数据与标签读取、二值异常检测、缓存生成、标准化和检查点校验 |
| `more_signal.py` | 共享 IGAT 网络 |
| `IGAT-Train.py` | 共享 IGAT 训练入口 |
| `RL_brain_dqn_M37.py`、`RL_brain_dqn_S53.py` | 两个 Q 网络、Double-DQN 更新、目标网络和回放 |
| `HRL_M37.py`、`HRL_S53.py` | 奖励、IPE 搜索、DQN 训练、预测和评估 |
| `release_support.py`、`reference_assets.json` | 共享路径、文件哈希、冻结预测和分数核验 |
| `requirements.txt` | Python 依赖版本 |

## 运行

安装 `requirements.txt` 中的依赖，把本地复跑所需文件放在以下位置：

```text
assets/
├── data/
│   ├── metrics_unlabel.csv
│   ├── event_label_mapping.csv
│   ├── cold_start.npz
│   ├── train.npz
│   ├── test_single.npz
│   └── test_multi.npz
└── models/
    ├── igat_full61.pt
    ├── hrl_M37.pt
    └── hrl_S53.pt
```

`IGAT_HRL_ASSETS` 可指定其他资产目录，`IGAT_HRL_METRICS_CSV` 可单独指定原指标 CSV。下面的输出路径要使用新位置：

```bash
python -m pip install -r requirements.txt
python run.py M37 hrl --mode verify --replay-dir runs/m37_replay
python run.py S53 hrl --mode predict --kind S --output runs/s53_predictions.jsonl
python run.py S53 hrl --mode evaluate --kind S --predictions runs/s53_predictions.jsonl
python run.py S53 hrl --mode train --run-dir runs/s53_dqn --compare-reference
python run.py M37 igat --output runs/igat_full61.pt --compare-reference
python run.py M37 cache --output-dir runs/rebuilt_cache --verify-against assets/data
```

`--kind S` 表示单根因，`--kind M` 表示多根因。DQN 重训输出为训练目录下的 `final.pt`，预测时可以用 `--policy` 指定。


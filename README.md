# Demo1 基于 BERT 的中文新闻文本分类

## 一、项目简介

基于 `bert-base-chinese` 实现中文新闻文本 **15 分类**任务。

整体流程：数据清洗 → 分词 → 微调 → 早停选优 → 评估 → 单条预测；训练过程指标通过 **SwanLab** 记录与可视化。

## 二、实验环境

| 依赖         | 版本       |
| ------------ | ---------- |
| Python       | 3.10.22    |
| torch        | 2.6.0+cu124 |
| transformers | 5.20.2     |
| datasets     | 5.2.0      |
| swanlab      | 0.10.7     |
| numpy        | 2.2.6      |

依赖清单见 `requirements.txt`：

```bash
pip install -r requirements.txt
```

- 硬件：NVIDIA GeForce RTX 4060 Laptop GPU（8 GB）
- 系统：Windows 10
- 开发工具：PyCharm + Anaconda 虚拟环境



## 三、运行方式

```bash
pip install -r requirements.txt   # 1. 安装依赖
python src/process.py    # 2. 数据处理
python src/train.py      # 3. 训练
python src/evaluate.py   # 4. 测试集评估
python src/predict.py    # 5. 单条预测，输入 q 退出
```

主要超参数（`src/config.py`）：

| 参数             | 取值   |
| ---------------- | ------ |
| `SEQ_LEN`        | 64     |
| `BATCH_SIZE`     | 32     |
| `LEARNING_RATE`  | 2e-5   |
| `DROPOUT`        | 0.1    |
| `EPOCHS`         | 5      |
| `WEIGHT_DECAY`   | 0.01   |
| `NUM_LABELS`     | 15     |

## 四、数据集

| 划分   | 样本数 |
| ------ | -----: |
| 训练集 |   3000 |
| 验证集 |   1000 |
| 测试集 |   1064 |

共 15 类：体育、财经、科技、军事、娱乐、房产、汽车、教育、旅游、世界、股票、农业、游戏、文化、故事。

## 五、核心实现

- **模型结构**：BERT 取 `[CLS]` 向量 → Dropout → Linear(768, 15)，分类头随机初始化。
- **损失函数**：CrossEntropyLoss，内部自带 softmax，训练时无需手动 softmax。
- **优化策略**：AdamW（`lr=2e-5`，`weight_decay=0.01`）+ 线性 warmup（预热比例 10%）。
- **早停机制**：监控验证集准确率，`patience=3`，连续 3 轮不提升即停止；指标创新高时保存 `best.pt`。
- **随机种子**：`set_seed(42)` 固定 python / numpy / torch / cuda；DataLoader 另建独立 `torch.Generator` 固定 shuffle 种子，与 dropout、权重初始化互不抢占随机数。
- **推理流程**：logits → softmax → argmax 得到预测类别，softmax 仅用于输出置信度。

## 六、实验结果

### 6.1 最终模型逐轮指标

配置：`lr=2e-5`、`dropout=0.1`、`batch_size=32`。

| Epoch | train_loss | train_acc | valid_loss | valid_acc |
| ----: | ---------: | --------: | ---------: | --------: |
|     1 |     1.7197 |    0.4813 |     0.6772 |    0.8120 |
|     2 |     0.5298 |    0.8537 |     0.6016 |    0.8270 |
|     3 |     0.3047 |    0.9180 | **0.5834** | **0.8420** |
|     4 |     0.1925 |    0.9530 |     0.6188 |    0.8310 |
|     5 |     0.1426 |    0.9647 |     0.6106 |    0.8340 |

- 最优验证准确率：**0.8420**（Epoch 3，对应保存的 `best.pt`）。
- 测试集准确率：**0.8271**。
- 早停在 Epoch 5 触发（计数器 3/3）。

### 6.2 超参数对比

统一条件：`seed=42` + 早停，每组训练 5 轮；`lr` 即 `LEARNING_RATE`。

| lr   | dropout | batch_size | 最优 valid_acc |
| ---- | ------: | ---------: | -------------: |
| 1e-5 |     0.1 |         32 |         0.8400 |
| 2e-5 |     0.1 |         32 |     **0.8420** |
| 3e-5 |     0.1 |         32 |         0.8370 |
| 5e-5 |     0.1 |         32 |         0.8390 |
| 3e-5 |     0.2 |         32 |         0.8420 |
| 3e-5 |     0.3 |         32 |         0.8350 |
| 3e-5 |     0.1 |         16 |         0.8410 |
| 3e-5 |     0.1 |         64 |         0.8360 |

### 6.3 结果分析

1. **学习率**：`2e-5` 最优；`1e-5` 收敛偏慢；`5e-5` 末轮 train_acc 达 0.9930，过拟合最重。
2. **Dropout**：`0.2` 与 `0.1` 持平（均为 0.8420），`0.3` 正则过强，降至 0.8350。
3. **Batch size**：16 > 32 > 64，小 batch 参数更新步数更多，收敛更充分。
4. **整体判断**：8 组实验验证准确率差距很小，只有 0.5% 左右，说明超参调整对模型上限提升不大。训练集准确率很高，验证损失后期上升，出现过拟合。早停和 dropout 起到了一定缓解作用

## 七、SwanLab 可视化

项目主页：https://swanlab.cn/@qincai/news_cls

| 实验名称                          | 运行链接                                          |
| --------------------------------- | ------------------------------------------------- |
| `final_best_lr2e-5_do0.1_bs32`    | https://swanlab.cn/@qincai/news_cls/runs/cg8fz4q6 |
| `grid_lr1e-5_do0.1_bs32`          | https://swanlab.cn/@qincai/news_cls/runs/9eo5o3g5 |
| `grid_lr2e-5_do0.1_bs32`          | https://swanlab.cn/@qincai/news_cls/runs/vaushub9 |
| `grid_lr5e-5_do0.1_bs32`          | https://swanlab.cn/@qincai/news_cls/runs/lh7cuc2q |
| `grid_lr3e-5_do0.2_bs32`          | https://swanlab.cn/@qincai/news_cls/runs/7rvvtcds |
| `grid_lr3e-5_do0.3_bs32`          | https://swanlab.cn/@qincai/news_cls/runs/rr6fgvvx |
| `grid_lr3e-5_do0.1_bs16`          | https://swanlab.cn/@qincai/news_cls/runs/xx8bzvkr |
| `grid_lr3e-5_do0.1_bs64`          | https://swanlab.cn/@qincai/news_cls/runs/gyp45f2z |
| 基线（3e-5 / 0.1 / 32）           | https://swanlab.cn/@qincai/news_cls/runs/2fbd5k2x |

图表包含 `train/loss`、`train/acc`、`valid/loss`、`valid/acc` 四类曲线。


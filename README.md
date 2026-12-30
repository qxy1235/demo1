# Demo1 基于 BERT 的中文新闻文本分类

## 一、项目简介

基于 `bert-base-chinese` 实现中文新闻文本 **15 分类**任务。

整体流程：数据清洗 → 分词 → 微调 → 早停选优 → 评估 → 单条预测；训练过程指标通过 **SwanLab** 记录与可视化，评估指标包含准确率与手写实现的 Macro 精确率 / 召回率 / F1。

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

| 参数            | 取值 |
| --------------- | ---- |
| `SEQ_LEN`       | 64   |
| `BATCH_SIZE`    | 32   |
| `LEARNING_RATE` | 2e-5 |
| `DROPOUT`       | 0.1  |
| `EPOCHS`        | 5    |
| `WEIGHT_DECAY`  | 0.01 |
| `WARMUP_RATIO`  | 0.1  |
| `PATIENCE`      | 3    |
| `SEED`          | 42   |
| `NUM_LABELS`    | 15   |

> 所有超参数统一收敛在 `config.py`，训练脚本中不含硬编码数值。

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
- **早停机制**：监控验证集准确率，`patience=3`，连续 3 轮不提升即停止；指标创新高时保存 `best.pt` 并记录最优轮次，训练结束后打印最优结果。
- **评估指标**：准确率 + 手写 Macro 精确率 / 召回率 / F1。
- **手写 P / R / F1 实现**（`src/evaluate.py` 中 `pr_macrof1`，不依赖 sklearn）：
  1. 逐样本比对真实标签与预测标签，按类别统计 TP、FP、FN；
  2. 逐类别计算 `P = TP / (TP + FP)`、`R = TP / (TP + FN)`、`F1 = 2PR / (P + R)`，分母为 0 时取 0；
  3. 对 15 个类别的 P、R、F1 分别求算术平均，得到 Macro 指标。
- **随机种子**：`set_seed(42)` 固定 python / numpy / torch / cuda；DataLoader 另建独立 `torch.Generator` 固定 shuffle 种子，与 dropout、权重初始化互不抢占随机数。
- **推理流程**：logits → softmax → argmax 得到预测类别，softmax 仅用于输出置信度。

## 六、实验结果

### 6.1 最终模型逐轮指标

配置：`lr=2e-5`、`dropout=0.1`、`batch_size=32`。

| Epoch | train_loss | train_acc | valid_loss | valid_acc | macro_p | macro_r | macro_f1 |
| ----: | ---------: | --------: | ---------: | --------: | ------: | ------: | -------: |
|     1 |     1.7197 |    0.4813 |     0.6772 |    0.8120 |  0.8199 |  0.7605 |   0.7636 |
|     2 |     0.5298 |    0.8537 |     0.6016 |    0.8270 |  0.8273 |  0.7992 |   0.8086 |
|     3 |     0.3047 |    0.9180 | **0.5834** | **0.8420** |  0.8418 |  0.8205 |   0.8285 |
|     4 |     0.1925 |    0.9530 |     0.6188 |    0.8310 |  0.8361 |  0.8066 |   0.8164 |
|     5 |     0.1426 |    0.9647 |     0.6106 |    0.8340 |  0.8388 |  0.8100 |   0.8198 |

- 最优验证准确率：**0.8420**（Epoch 3，对应保存的 `best.pt`）。
- 5 轮跑满结束，早停未触发（最大计数器 2/3）。

### 6.2 测试集结果

| 指标     |     取值 |
| -------- | -------: |
| Accuracy |   0.8271 |
| Macro-P  |   0.8237 |
| Macro-R  |   0.8113 |
| Macro-F1 |   0.8149 |

Macro-F1 比 Accuracy 低约 1.2 个百分点，说明样本量少的类别（如股票、军事等）表现弱于整体，类别不均衡对指标有影响。

### 6.3 超参数对比

统一条件：`seed=42`，每组训练 5 轮；`lr` 即 `LEARNING_RATE`。

| lr   | dropout | batch_size | 最优 valid_acc | 最优轮次 | 是否早停 |
| ---- | ------: | ---------: | -------------: | -------: | -------- |
| 1e-5 |     0.1 |         32 |         0.8400 |        3 | 否       |
| 2e-5 |     0.1 |         32 |     **0.8420** |        3 | 否       |
| 3e-5 |     0.1 |         32 |         0.8370 |        2 | 是       |
| 5e-5 |     0.1 |         32 |         0.8390 |        3 | 否       |
| 3e-5 |     0.2 |         32 |     **0.8420** |        2 | 是       |
| 3e-5 |     0.3 |         32 |         0.8350 |        3 | 否       |
| 3e-5 |     0.1 |         16 |         0.8410 |        3 | 否       |
| 3e-5 |     0.1 |         64 |         0.8360 |        3 | 否       |

### 6.4 结果分析

1. **学习率**：`2e-5` 最优（0.8420），`1e-5` 收敛偏慢（Epoch 1 准确率仅 0.8120），`3e-5` 在第 2 轮达到峰值后连续 3 轮不提升触发早停。
2. **Dropout**：`0.2` 与 `0.1` 持平（均 0.8420），`0.3` 正则过强降至 0.8350。
3. **Batch size**：16（0.8410）> 32（0.8370）> 64（0.8360），小 batch 参数更新步数更多，收敛更充分。
4. **整体判断**：8 组实验验证准确率集中在 **0.8350 ~ 0.8420**，极差 0.7%（约 7 条验证样本），说明超参调整对模型上限提升有限。
5. **过拟合现象**：训练集准确率最高到 0.9647，验证损失在 Epoch 3 之后回升（0.5834 → 0.6188），属典型过拟合，早停与 dropout 起到一定缓解作用。

## 七、SwanLab 可视化

项目主页：https://swanlab.cn/@qincai/news_cls

| 实验名称                   | 运行链接                                          |
| -------------------------- | ------------------------------------------------- |
| `final_lr2e-05_do0.1_bs32` | https://swanlab.cn/@qincai/news_cls/runs/mp1zplpv |
| `lr1e-05_do0.1_bs32`       | https://swanlab.cn/@qincai/news_cls/runs/fjgbjo8k |
| `lr2e-05_do0.1_bs32`       | https://swanlab.cn/@qincai/news_cls/runs/f2hxu3ao |
| `lr3e-05_do0.1_bs32`       | https://swanlab.cn/@qincai/news_cls/runs/lniwrea1 |
| `lr5e-05_do0.1_bs32`       | https://swanlab.cn/@qincai/news_cls/runs/zmf8cxyd |
| `lr3e-05_do0.2_bs32`       | https://swanlab.cn/@qincai/news_cls/runs/p6wwxj9u |
| `lr3e-05_do0.3_bs32`       | https://swanlab.cn/@qincai/news_cls/runs/c5c493hi |
| `lr3e-05_do0.1_bs16`       | https://swanlab.cn/@qincai/news_cls/runs/f6daa7vk |
| `lr3e-05_do0.1_bs64`       | https://swanlab.cn/@qincai/news_cls/runs/q0jqwtzr |

图表包含 `train/loss`、`train/acc`、`valid/loss`、`valid/acc`、`valid/macro_p`、`valid/macro_r`、`valid/macro_f1` 七类曲线。


# Demo1 基于 BERT 的中文新闻文本分类

## 一、项目简介

基于 `bert-base-chinese` 实现中文新闻文本 **15 分类**任务。

整体流程：数据清洗 → 分词 → 动态 padding → 微调 → 早停选优 → 评估 → 单条预测；训练过程指标通过 **SwanLab** 记录与可视化，评估指标包含准确率与手写实现的 Macro 精确率 / 召回率 / F1。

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

**超参数统一放在 `src/params.json`：

| 参数            | 取值  | 说明             |
| --------------- | ----- | ---------------- |
| `seed`          | 42    | 全局随机种子     |
| `seq_len`       | 64    | 最大序列长度     |
| `batch_size`    | 16    | 批大小           |
| `learning_rate` | 3e-5  | 学习率           |
| `dropout`       | 0.1   | 分类头 dropout   |
| `num_labels`    | 15    | 类别数           |
| `epochs`        | 5     | 最大训练轮数     |
| `weight_decay`  | 0.01  | AdamW 权重衰减   |
| `warmup_ratio`  | 0.1   | 线性预热比例     |
| `patience`      | 3     | 早停容忍轮数     |

`config.py` 读取该文件并暴露为常量（`SEQ_LEN`、`BATCH_SIZE` 等），其他脚本只依赖 `config`。

## 四、数据集

| 划分   | 样本数 |
| ------ | -----: |
| 训练集 |   3000 |
| 验证集 |   1000 |
| 测试集 |   1064 |

共 15 类：体育、财经、科技、军事、娱乐、房产、汽车、教育、旅游、世界、股票、农业、游戏、文化、故事。

原始文件每行由 `_!_` 连接五个字段：

```
id _!_ label_code _!_ label _!_ title _!_ keywords
```

清洗时用 `line.split(SEP, 4)` 切分，取 `parts[3]` 作为输入文本，
## 五、核心实现

- **模型结构**：BERT 取 `[CLS]` 向量 → Dropout → Linear(768, 15)，分类头随机初始化。
- **损失函数**：CrossEntropyLoss，内部自带 softmax，训练时无需手动 softmax。
- **优化策略**：AdamW（`lr=3e-5`，`weight_decay=0.01`）+ 线性 warmup（预热比例 10%）。
- **动态 padding**：预处理阶段只做截断（`truncation=True, max_length=64`），不预先补齐；`DataLoader` 通过 `collate_fn=DataCollatorWithPadding(tokenizer)`，在每个 batch 内补齐到该 batch 最长样本。相比固定补到 64，可减少无效 padding 计算，节省显存与时间。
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

配置：`lr=3e-5`、`dropout=0.1`、`batch_size=16`。

| Epoch | train_loss | train_acc | valid_loss | valid_acc | macro_p | macro_r | macro_f1 |
| ----: | ---------: | --------: | ---------: | --------: | ------: | ------: | -------: |
|     1 |     1.3969 |    0.5867 |     0.6340 |    0.8200 |  0.7912 |  0.7941 |   0.7906 |
|     2 |     0.4472 |    0.8730 |     0.6112 |    0.8310 |  0.8341 |  0.7822 |   0.7886 |
|     3 |     0.1957 |    0.9460 |     0.6175 |    0.8410 |  0.8396 |  0.8226 |   0.8287 |
|     4 |     0.0944 |    0.9787 |     0.6466 |    0.8430 |  0.8442 |  0.8249 |   0.8318 |
|     5 |     0.0463 |    0.9933 | **0.6599** | **0.8440** |  0.8424 |  0.8257 |   0.8317 |

- 最优验证准确率：**0.8440**（Epoch 5，对应保存的 `best.pt`）。
- 5 轮跑满结束，早停未触发（最大计数器 2/3）。

### 6.2 测试集结果

| 指标     |     取值 |
| -------- | -------: |
| Accuracy |   0.8421 |
| Macro-P  |   0.8416 |
| Macro-R  |   0.8309 |
| Macro-F1 |   0.8352 |

Macro-F1 比 Accuracy 低约 0.7 个百分点，说明样本量少的类别（如股票、军事等）表现略弱于整体，类别不均衡对指标有影响。

### 6.3 超参数对比

统一条件：`seed=42`，每组训练 5 轮；`lr` 即 `learning_rate`。采用控制变量法：先固定 `dropout=0.1`、`batch_size=32` 扫描学习率，再固定 `lr=3e-5`、`batch_size=32` 扫描 dropout，最后固定 `lr=3e-5`、`dropout=0.1` 扫描 batch size。

| lr   | dropout | batch_size | 最优 valid_acc | 最优轮次 | 是否早停 |
| ---- | ------: | ---------: | -------------: | -------: | -------- |
| 1e-5 |     0.1 |         32 |         0.8310 |        3 | 否       |
| 2e-5 |     0.1 |         32 |         0.8360 |        3 | 否       |
| 3e-5 |     0.1 |         32 |         0.8380 |        3 | 否       |
| 5e-5 |     0.1 |         32 |         0.8340 |        2 | 是       |
| 3e-5 |     0.2 |         32 |         0.8410 |        5 | 否       |
| 3e-5 |     0.3 |         32 |         0.8320 |        5 | 否       |
| 3e-5 |     0.1 |         16 |     **0.8440** |        5 | 否       |
| 3e-5 |     0.1 |         64 |         0.8370 |        3 | 否       |

### 6.4 结果分析

1. **学习率**：`3e-5` 最优（0.8380），`1e-5` 收敛偏慢（Epoch 1 准确率仅 0.7760），`5e-5` 在 Epoch 2 见顶后连续 3 轮不提升，触发早停。
2. **Dropout**：`0.2`（0.8410）略优于 `0.1`（0.8380），`0.3`（0.8320）正则过强，收敛不足。
3. **Batch size**：16（0.8440）> 32（0.8380）> 64（0.8370），小 batch 参数更新步数更多，收敛更充分，是本轮最优配置的关键因素。
4. **整体判断**：8 组实验验证准确率集中在 **0.8310 ~ 0.8440**，极差 1.3%（约 13 条验证样本），说明超参调整对模型上限提升有限，瓶颈在 3000 条训练数据量。
5. **过拟合现象**：训练集准确率最高到 0.9933，验证损失在 Epoch 3 之后持续回升（0.6175 → 0.6466 → 0.6599），属典型过拟合，早停与 dropout 起到一定缓解作用。

## 七、SwanLab 可视化

项目主页：https://swanlab.cn/@qincai/news_cls

| 实验名称                     | 运行链接                                          |
| ---------------------------- | ------------------------------------------------- |
| `final_lr3e-05_do0.1_bs16`   | https://swanlab.cn/@qincai/news_cls/runs/irtmv93f |
| `lr1e-05_do0.1_bs32`         | https://swanlab.cn/@qincai/news_cls/runs/6ulq45qn |
| `lr2e-05_do0.1_bs32`         | https://swanlab.cn/@qincai/news_cls/runs/xokwnc8v |
| `lr3e-05_do0.1_bs32`         | https://swanlab.cn/@qincai/news_cls/runs/mpz1oqz1 |
| `lr5e-05_do0.1_bs32`         | https://swanlab.cn/@qincai/news_cls/runs/v6the65t |
| `lr3e-05_do0.2_bs32`         | https://swanlab.cn/@qincai/news_cls/runs/xq0lefsf |
| `lr3e-05_do0.3_bs32`         | https://swanlab.cn/@qincai/news_cls/runs/necwiumg |
| `lr3e-05_do0.1_bs16`         | https://swanlab.cn/@qincai/news_cls/runs/6j7cmmce |
| `lr3e-05_do0.1_bs64`         | https://swanlab.cn/@qincai/news_cls/runs/k0d3qbvd |

图表包含 `train/loss`、`train/acc`、`valid/loss`、`valid/acc`、`valid/macro_p`、`valid/macro_r`、`valid/macro_f1` 七类曲线。


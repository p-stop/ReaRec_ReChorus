# ReaRec-ERL on ReChorus

机器学习理论课期末大作业（推荐系统专题）：基于 **ReChorus** 推荐框架复现前沿序列推荐算法 **ReaRec-ERL**（*Think Before Recommend: Unleashing the Latent Reasoning Power for Sequential Recommendation*, arXiv:2503.22675），并完成三项关键改进及多模型对照实验。

- **小组成员**：王欣然（24334123）、程锦帅（24334024）

## 主要改进

1. **数学严格等价的对数域稳定 KL 损失**：解决原版 `F.kl_div` 在小温度（$\tau=0.07$）大词表下因 softmax 概率下溢为 0 引发的反向传播梯度 NaN 崩溃问题（`code/ReChorus/src/models/sequential/ReaRecERL.py` 中的 `pairwise_kl`）。
2. **全物品温度缩放交叉熵损失**：将 ReChorus 默认 BPR 成对采样损失升级为排除 padding 类的全物品温度缩放交叉熵，并构建对齐骨干的控制变量基线 `SASRecCE`、`GRU4RecCE`。
3. **单行缓存掩码与按对累加显存轻量化**：追加推理步仅生成单行因果掩码复用历史 KV Cache，成对 KL 按状态对循环累加避免构造 $B\times T\times T\times N$ 四维张量，显著降低峰值显存。

## 目录结构

```text
├── README.md                              # 项目说明与复现指南
├── requirements.txt                       # Python 依赖清单
├── code/ReChorus/                         # 基于 ReChorus 的扩展实现（不覆盖上游公共源码）
│   └── src/
│       ├── helpers/
│       │   ├── FairSeqReader.py           # 序列前缀数据读取与右填充对齐
│       │   └── FairRunner.py              # 全物品排序评测与验证早停
│       ├── utils/
│       │   └── rearec_layers.py           # 支持 KV Cache 的因果 Transformer 编码层
│       └── models/sequential/
│           ├── ReaRecERL.py               # ReaRec-ERL 模型与稳定对数域 pairwise_kl
│           ├── SASRecCE.py                # 共享骨干的全物品交叉熵控制组
│           └── FairBaselines.py           # 原版 SASRec / GRU4Rec 及 GRU4RecCE 适配
├── scripts/                               # 数据准备、单次训练、调参与正式批量调度脚本
├── tests/                                 # 正确性、KL 数值稳定性与调度器单元测试
├── docs/                                  # 方法核查、数据协议与 KL 故障复盘记录
└── formal/formal_20261015T195202/         # 正式实验锁定超参数配置（locked_selections.json）
```

## 快速开始

### 1. 安装依赖

推荐使用 Python 3.11 环境（测试环境：Python 3.11.9, PyTorch 2.5.1+cu118）：

```bash
pip install -r requirements.txt
```

### 2. 数据准备与审计

支持 ReChorus 的 `Grocery_and_Gourmet_Food` 与 `MovieLens_1M` 两个数据集：

```bash
python scripts/prepare_data.py
python scripts/audit_data.py
```

### 3. 运行单元测试

```bash
pytest tests -q
```

### 4. 单次训练与评测示例

支持模型：`SASRec`、`GRU4Rec`、`SASRecCE`、`GRU4RecCE`、`ReaRecERL`。

```bash
# 在 Grocery_and_Gourmet_Food 上训练并评测 ReaRec-ERL（锁定配置）
python scripts/run_experiment.py \
  --model ReaRecERL \
  --dataset Grocery_and_Gourmet_Food \
  --run_id demo_erl_grocery_s42 \
  --device cuda \
  --seed 42 --epoch 50 --early_stop 10 \
  --batch_size 64 --eval_batch_size 128 --history_max 50 \
  --emb_size 64 --num_layers 2 --num_heads 2 --inner_size 256 \
  --dropout 0.2 --lr 0.001 --temperature 0.07 \
  --reason_step 2 --kl_weight 0.05 \
  --evaluate_test
```

完整 10 组锁定超参数详见 `formal/formal_20261015T195202/locked_selections.json`。

## 主要测试结果（三随机种子均值 ± 样本标准差）

| 数据集 | 模型 | NDCG@10 | HR@10 | NDCG@20 | HR@20 |
|---|---|---:|---:|---:|---:|
| Grocery | SASRec（原版） | 0.032960 ± 0.000280 | 0.061712 ± 0.000681 | 0.040872 ± 0.001083 | 0.093204 ± 0.004739 |
| Grocery | GRU4Rec（原版） | 0.022034 ± 0.001704 | 0.044048 ± 0.002216 | 0.029266 ± 0.001635 | 0.072906 ± 0.002477 |
| Grocery | SASRecCE（控制组） | 0.047608 ± 0.000147 | 0.083487 ± 0.000454 | 0.056961 ± 0.000071 | 0.120678 ± 0.000551 |
| Grocery | GRU4RecCE（控制组） | 0.043649 ± 0.001907 | 0.078787 ± 0.002594 | 0.052890 ± 0.001665 | 0.115592 ± 0.001673 |
| Grocery | **ReaRec-ERL（本文）** | **0.048564 ± 0.000707** | **0.086484 ± 0.001093** | **0.058466 ± 0.000803** | **0.125832 ± 0.003253** |
| MovieLens | SASRec（原版） | 0.076161 ± 0.003395 | 0.142394 ± 0.006374 | 0.094498 ± 0.002931 | 0.215618 ± 0.005309 |
| MovieLens | GRU4Rec（原版） | 0.068677 ± 0.002379 | 0.129185 ± 0.005715 | 0.085800 ± 0.003333 | 0.196964 ± 0.010659 |
| MovieLens | SASRecCE（控制组） | **0.088985 ± 0.001922** | **0.164060 ± 0.001935** | 0.107681 ± 0.002950 | 0.238327 ± 0.008388 |
| MovieLens | GRU4RecCE（控制组） | 0.085821 ± 0.003477 | 0.155834 ± 0.004176 | 0.103507 ± 0.002357 | 0.226162 ± 0.001405 |
| MovieLens | **ReaRec-ERL（本文）** | 0.088693 ± 0.001803 | 0.161627 ± 0.002624 | **0.108162 ± 0.002246** | **0.238790 ± 0.003948** |

## 致谢与参考

- ReaRec: https://github.com/TangJiakai/ReaRec
- ReChorus: https://github.com/THUwangcy/ReChorus

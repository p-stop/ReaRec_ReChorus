# 方法核查与移植边界

## 固定来源
- 论文：arXiv 2503.22675 v3（2025-08-01）；未核查 2026 期刊终稿全部变化。
- ReaRec：`7f46432cba8435ae15fc744c53715024c3b2d32c`。
- ReChorus：`c164ec4303cc20ddcfbd1b57de366a481811d1e5`。
- 本项目是 ReChorus 上的 ID-only、SASRec 骨干方法级移植，不是作者全部数据/骨干/数值结果复现。

## 论文 → 作者实现 → 本实现
| 项目 | 核对结果与决定 |
|---|---|
| 聚合 | 作者 `model_output` 有 K+1 个状态，包含 r0。采用 mean(r0,...,rK)，不依据论文公式中的 1/K 猜测数量。 |
| 基础骨干 | 作者后归一化 Transformer、GELU、两处 LayerNorm、共享逐层 KV cache、输入 LayerNorm/Dropout。仅复制已审阅 attention/FFN/encoder 类至独立 rearec_layers.py；包装器自行适配。 |
| 匹配控制组 | SASRecCE 与 ReaRecERL 共用同一类实现；零步模型结构和参数完全一致，统一全物品 CE、温度、FFN、初始化、dropout 与物品空间。 |
| 推理 token | 上一步隐藏状态加独立推理位置嵌入，使用同一骨干与已有历史 KV。K=2 对应 r0,r1,r2。 |
| CE | 作者包含 padding 类，本实现去除 padding 类，标签由框架正整数 ID 减 1。训练与评估合法空间均为 1..N。 |
| KL | 公开稿 Eq.(7) 使用 i<j 求和；作者实际是所有有序非对角 (i,j)，先对物品求和，再对 B×T×(T-1) 求均值。本实现跟随作者代码而非把公式与实现混用。 |
| detach 与方向 | F.kl_div(log p_i.detach(), p_j) = KL(p_j || stopgrad(p_i))，梯度经过 p_j，包括其熵项；L=CE−λKL。 |
| 内存 | 按有序状态对累加 B×N 项，避免构造 B×T×T×N。小张量与作者广播版比较数值和梯度。 |
| 零步 | K=0 时 KL=0，不对空集合取均值。 |
| padding | 框架右 padding、ID=0；有效位置从最早有效历史起编号为 0..L−1。作者左 padding 且 padding=最后 ID。等价有效键掩码，动态历史宽度替代作者常量 50。 |
| cached attention | 新 token 的查询只使用最后一行 causal mask，避免作者完整 mask 的多余广播；不改变有效输出。 |
| 原版 SASRec / GRU4Rec | 不改上游类的训练 forward、参数化、初始化及 BPR 风格默认目标；通过子类接入公共数据/评价。全物品评分复用原类得到的用户向量，避免构造 B×N×D 候选特征。 |
| GRU4RecCE | 保留原版 GRU 骨干，仅改全物品 CE/温度，是 GRU 目标控制，不宣称与 Transformer 参数完全匹配。 |
| 噪声 | 作者 ERL 引用了本类未定义的 noise_factor，且其 loss 只使用干净半批。本阶段不实现这条额外噪声分支；PRL 未实现。 |
| 初始化 | 保留 author normal(std=.02)，但 padding 行显式置零；CE 排除 padding 让该行不参与分类梯度。 |
| 测试集 | 不调用原 main.py 的训练前 test；新增严格入口默认只验证，只有显式 --purpose formal --evaluate_test 才最终测试。 |

## 公平性与限制
- 原版两基线用于框架同类别对比，机制归因主要比较 SASRecCE 与 ERL，而非把原版骨干差异都归为推理收益。
- 同样的数据、历史前缀、监督样本数、全物品空间与过滤规则；本轮仅 smoke，不形成主结果表。
- GPU 与其他任务竞争时不把 wall time 当作独占吞吐或加速结论。
- 没有添加 GNN、语义编码、在线 API、PRL 或提前停止策略。
- 上游 ReChorus 有 LICENSE；当前 ReaRec 副本未见顶层 LICENSE。保留来源说明，不自动公开发布或重新许可作者代码。

## 2026-10-15 全数据预实验发现的数值修复

MovieLens 原配置在第1369批发生非有限梯度。实际失败 logits 均有限（约 −54.28 到51.25），但 softmax 有1个概率下溢为0。概率目标版本 F.kl_div 的目标侧反向在零概率处产生NaN；原论文/作者写法本身没有防护。本项目已保存失败批次用于复验，不以裁剪/丢批掩盖问题。

改用 logp=log_softmax(logits)，逐对计算 exp(logp_j)*(logp_j−stopgrad(logp_i))。仍为相同方向、相同有序对均值和负KL权重，无概率截断、无改温度/学习率。真实失败批次旧/新KL均为34.13589096069336，旧梯度有3125个非有限值，新梯度全部有限。极端分布再与float64参考梯度比较；正常区间保留原作者广播数值/梯度等价测试。

两套数据的ERL单轮将用新run_id重跑。此前失败及已成功记录均不覆盖；本修复只保证处理概率下溢，不保证负KL目标在任意训练长度下均稳定，也不等于模型效果得到保证。

# 数据和评估协议 v1（本轮实现与测试）

## 数据版本与切分
- Grocery：直接使用固定 ReChorus commit 已提供的 train/dev/test，不改变事件归属或框架 ID。每用户最后两次交互分别为 dev/test。丢弃原 sampled negatives 列，统一全物品评价。
- Grocery 源 ASIN/reviewerID 映射未包含在框架 CSV 中；mapping.json 明确仅为框架整数 ID 恒等映射，不能冒称恢复原始 Amazon 字符串 ID。
- MovieLens：官方 ml-1m.zip；检查 ZIP CRC，仅打开指定 ratings.dat，不执行 notebook、不通用解压。
- 按框架 TopK notebook：rating>=4，按正反馈迭代 5-core，全局日历跨度 80%/90% 分界，dev/test 去掉训练未出现的用户和物品；不是按用户留一，也不是样本数 80/10/10。
- notebook 使用未指定时区的 datetime.fromtimestamp；本项目显式 UTC 日历日以便复现，记录真实边界和来源 hash。这是明确的实现约定，不宣称与所有机器执行 notebook 字节相同。
- 五核心是上游数据构建惯例，使用全量正交互做数据集筛选，属于预先确定基准的数据选择，不把这种设置说成严格无未来统计的生产评估。
- Grocery catalog 基于整个已给定数据集，转导 ID 空间；MovieLens catalog 仅训练物品。模型不使用留出流行度或文本表示。

## 历史与重复
- 字段只读取 user_id/item_id/time，必须为非空整数；不使用 eval 或不明 pickle。
- ID=0 为 padding；合法物品连续 1..N；第一条无历史事件不作为监督样本，但保留在后续历史。
- 排序键 `(user_id,time,split_order,row_index)`；同秒/同日并列时使用 train<dev<test 后按原文件行序。并列时间没有更细真实顺序，作为基准约定而非声称恢复真实先后。
- 用唯一事件行维护 position，避免按 (user,item,time) merge 时重复事件产生笛卡尔膨胀。
- 每条事件只看其 position 之前的历史，不含当前事件或其后事件。重复物品 ID 不等于当前事件泄漏；分别核查。
- 训练只用此前训练历史；dev 使用此前 train/dev 事件；test 使用此前 train/dev/test 事件，模拟在线已观测历史。后两者不更新模型参数。
- Reader 拒绝某用户留出事件出现在其训练事件之前的切分；报告历史分位数、空历史、并列时间及重复目标。
- 所有模型逐交互前缀监督，历史最大 50；不额外给 ERL 整序列逐位置监督。
- 原版 BPR 负采样排除该用户全部训练点击，与上游一致，不读取 dev/test 点击来抽负样本；CE 不进行无用负采样。

## 全物品评价
- 为每个样本对合法 catalog 1..N 打分，目标自然恰好出现一次，padding 不进入分类/排序。
- 过滤该样本之前已观测的全部物品（不仅截断的最后 50 条）；若目标为重复消费，恢复目标分数。
- 绝不以 residual_clicked_set 过滤未来 dev/test 项：未发生的留出正例仍是当前候选竞争项。
- 单正例 HR@10/20、NDCG@10/20；按样本平均（MovieLens 同一用户多样本并非用户宏平均）。
- ties 采用悲观排名 `count(score>=target_score)`，与 ReChorus evaluate_method 一致。
- checkpoint / 超参数只按 dev NDCG@10；相同验证指标保留最早 checkpoint；默认不评价 test。
- smoke 使用明确标记的前 N 个训练/验证样本，仅测工程连通性，不代表正式指标。
- CPU/共享 GPU smoke 时间不是正式性能测量，不能据此宣称算法速度优势。

## 审计产物
`results/data_audit.json`；各数据目录的 `mapping.json`、`provenance.json`、CSV SHA256。
正式训练前先通过所有数据和指标测试；本轮没有测试集调参或逐样本事后挑最佳推理步。

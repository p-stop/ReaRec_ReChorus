# KL 数值失败复盘（2026-10-15）

## 证据链
1. 原十项全数据单轮预实验：9成功，MovieLens ERL失败，错误为 Non-finite gradient，不是OOM。
2. 相同seed42、batch64、K2、λ0.05、lr0.001的诊断运行在第1369批再次失败。
3. 实际失败batch的logits形状为64×3×3125，所有logits有限，min=-54.28181457519531、max=51.246856689453125，softmax有1项等于0。
4. 在CPU载入本项目保存的纯tensor（weights_only=True）回放：旧KL和稳定KL值均34.13589096069336；旧梯度3125项非有限，新梯度全部有限。
5. 修复前新增测试明确失败：3 failed, 2 passed；修复后全套48 passed。

## 修复
先计算 logp=log_softmax(logits)，再计算概率 exp(logp)，用概率乘 logp 差构成 KL。被比较的参考分布仍 detach。负KL、所有有序非对角对的均值、CE、温度、学习率均保持原样。

这不是给概率加epsilon，也不是将目标侧detach（后者会错误地切断需要的梯度），更不是忽略异常batch。仍遵守同一数学目标。

## 产物
- 原失败：runs/pilot_MovieLens_1M_ReaRecERL_20261015T112306/
- 诊断失败：runs/diagnostic_erl_movielens_20261015/（含 failure_step_logits.pt、failure_diagnostic.json）
- CPU回放：results/kl_failure_replay.json
- 失败回归日志：results/kl_regression_before.log
- 修复后日志：results/kl_stability_all_tests.log / .xml
- 回归测试：tests/test_kl_stability.py
- 修复前源码：docs/kl_stability_before_20261015/
- 稳定ERL重跑计划：configs/stage3_erl_stable_retry_20261015.json

## 边界
完整训练是否稳定必须看重跑结果，不能仅凭单batch测试宣称解决所有训练问题。负KL鼓励分布差异，可能产生过强分离；后续多epoch调参须记录CE/KL分量并以验证NDCG判断，而非只看总loss。

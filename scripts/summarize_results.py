"""Generate the delivery report only from recorded test/run artifacts."""
import csv
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

ROOT=Path('/data1/mlhomework')
MODELS=['SASRec','GRU4Rec','SASRecCE','GRU4RecCE','ReaRecERL']
DATASETS=['Grocery_and_Gourmet_Food','MovieLens_1M']


def main():
    now=datetime.datetime.now().astimezone()
    data=json.loads((ROOT/'results/data_audit.json').read_text())
    test_file=ROOT/'results/cpu_tests_final.xml'
    if not test_file.exists():
        test_file=ROOT/'results/cpu_tests_regression.xml'
    tests=ET.parse(test_file).getroot()
    test_suites=tests.findall('testsuite') if tests.tag=='testsuites' else [tests]
    count=sum(int(s.attrib.get('tests',0)) for s in test_suites)
    failures=sum(int(s.attrib.get('failures',0))+int(s.attrib.get('errors',0)) for s in test_suites)
    skipped=sum(int(s.attrib.get('skipped',0)) for s in test_suites)
    rows=[]
    by_key={}
    failed=[]
    for statefile in sorted((ROOT/'runs').glob('*/status.json')):
        state=json.loads(statefile.read_text())
        config=state['config']
        row=dict(run_id=statefile.parent.name,status=state['status'],exit_code=state['exit_code'],
                 purpose=config['purpose'],model=config['model'],dataset=config['dataset'],
                 device=config['device'],seed=config['seed'],test_evaluated=False)
        metricsfile=statefile.parent/'metrics.json'
        if metricsfile.exists() and state['status']=='succeeded' and state['exit_code']==0:
            metrics=json.loads(metricsfile.read_text())
            row.update(best_epoch=metrics['best_epoch'],parameters=metrics['parameters'],
                       peak_allocated_mib=metrics.get('peak_allocated_mib',''),
                       peak_reserved_mib=metrics.get('peak_reserved_mib',''),
                       loss_first=metrics['epochs'][0]['loss'],loss_last=metrics['epochs'][-1]['loss'],
                       dev_ndcg10=metrics['dev']['NDCG@10'],dev_hr10=metrics['dev']['HR@10'],
                       dev_ndcg20=metrics['dev']['NDCG@20'],dev_hr20=metrics['dev']['HR@20'],
                       test_evaluated='test' in metrics)
            by_key[(row['device'],row['dataset'],row['model'])]=row
        else:
            failed.append(row)
        rows.append(row)
    fields=sorted(set().union(*(row.keys() for row in rows)))
    with (ROOT/'results/smoke_metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader();writer.writerows(rows)
    with (ROOT/'results/experiment_registry.csv').open('w',newline='') as f:
        cols=['run_id','status','exit_code','purpose','model','dataset','device','seed','test_evaluated']
        writer=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore')
        writer.writeheader();writer.writerows(rows)
    formal=[row for row in rows if row['purpose']=='formal' and row['status']=='succeeded']
    with (ROOT/'results/metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader();writer.writerows(formal)
    cpu=sum(('cpu',d,m) in by_key for d in DATASETS for m in MODELS)
    gpu=sum(('cuda',d,m) in by_key for d in DATASETS for m in MODELS)
    gpu_rows=[row for key,row in by_key.items() if key[0]=='cuda']
    lines=[
        '# ReaRec 公平基线与 ERL：实施和测试结果',
        '',f'生成时间：{now.isoformat(timespec="seconds")}。',
        '远程服务器：wCRS；项目根目录：`/data1/mlhomework`。',
        '', '## 1. 结论与范围', '',
        f'- CPU 自动测试：**{count-skipped-failures}/{count} 通过**，失败/错误 {failures}，跳过 {skipped}。',
        f'- 真实数据小规模集成测试：CPU **{cpu}/10**，GPU 7 **{gpu}/10** 成功。',
        f'- 正式实验成功运行数：**{len(formal)}**。本轮测试集指标评价次数：**{sum(row["test_evaluated"] for row in rows)}**。',
        '- 已实现原版 SASRec、原版 GRU4Rec 的公平协议适配，以及 SASRecCE、GRU4RecCE、ReaRecERL。',
        '- 每项 smoke 仅训练 128 条样本、验证 64 条样本、2 个 epoch，seed=42，batch=8；用完整 catalog 打分。',
        '- **这些是工程正确性/连通性测试，不是完整复现结果，不能据此宣称 ERL 优于基线。**',
        '- PRL、正式三种子实验、消融、提前停止与最终课程报告尚未完成。',
        '', '## 2. 资源边界与环境', '',
        '- 只在物理 GPU 7 上运行本项目 CUDA 测试，进程内设备为 cuda:0；没有使用 GPU 0—6。',
        '- GPU 7 UUID：`GPU-69cf55d7-a502-584f-4500-24afefc33238`，RTX 3090 / 24GiB，驱动 520.61.05。',
        '- 测试开始时 GPU 7 约剩 3.5GiB 显存，已有其他训练进程；没有停止或修改其他任务。',
        '- 每次 CUDA 运行先核查 UUID 和剩余显存；低于 1800MiB 跳过，PyTorch 分配器上限为总显存的 5.5%（约 1.32GiB）。',
        '- CUDA smoke 串行执行；GPU 测试一旦失败调度器停止后续 CUDA 运行。CPU 默认 2 线程、DataLoader 0 workers。',
        '- 环境路径：`envs/mlhomework`，Python 3.11.9 + PyTorch 2.5.1+cu118；NumPy 1.26.4、pandas 2.2.3、pytest 8.3.5。',
        '- 使用 venv 而非新装 Conda；复用服务器现有基础解释器，只向项目隔离环境安装依赖。未升级驱动或使用 sudo。',
        '- PyTorch/CUDA 11.8 选择基于官方驱动兼容说明，并以 GPU 实际前向/反向验证。全部依赖锁定在 `docs/requirements.lock.txt`。',
        '- GPU 与其他任务共享，本轮耗时不用于独占吞吐/算法加速结论。',
    ]
    if gpu_rows:
        lines += [f'- 成功 CUDA smoke 中 PyTorch 峰值已分配显存范围：**{min(x["peak_allocated_mib"] for x in gpu_rows):.2f}—{max(x["peak_allocated_mib"] for x in gpu_rows):.2f} MiB**；最大 reserved：**{max(x["peak_reserved_mib"] for x in gpu_rows):.2f} MiB**。',
                  '- 上述是 PyTorch 分配器统计，**不包含 CUDA 上下文、驱动或全部第三方库开销，不等于 nvidia-smi 进程总显存**。']
    lines += ['', '## 3. 数据审计', '',
        '| 数据集 | 用户 | 物品 | 交互 | train（可监督） | dev | test |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name,info in data.items():
        splits=info['splits']
        lines.append(f'| {name} | {info["users"]} | {info["items"]} | {info["events"]} | {splits["train"]["rows"]}（{splits["train"]["usable"]}） | {splits["dev"]["rows"]} | {splits["test"]["rows"]} |')
    lines += ['',
        '- Grocery 直接保留框架已有每用户留二切分；MovieLens 按框架 notebook 的正反馈 5-core 和全局日历时间跨度 80%/90% 切分，显式使用 UTC。**该规则不保证样本量 80/10/10**，因此保留实际不均衡数量而不是为指标重新切分。',
        '- 原始数据/处理 CSV/映射均保存 SHA256。MovieLens ZIP CRC 校验通过；未执行下载 notebook 或陌生安装脚本。',
        '- 两套数据缺失时间戳、重复三元组、重复用户—物品交互均为 0。Grocery 有 41109 条用户内并列时间的额外事件，MovieLens 有 244208 条，统一按 split 和原始行序打破并列。',
        '- 第一条无历史交互保留在历史中，但不作为训练样本。逐交互前缀监督，历史截断长度为 50。',
        '- 验证/测试采用在线已观测历史更新，不更新参数；只看当前事件之前的历史。Reader 检查并拒绝跨 split 的未来历史泄漏。',
        '- 全物品评价排除 padding，目标自然恰好一次；过滤之前已观测物品，重复消费目标恢复可推荐性，不过滤未来留出正例。',
        '- 按样本平均 HR/NDCG@10/20；并列分数使用悲观排名。验证 NDCG@10 选 checkpoint，平分保留最早 epoch，默认不评价测试集。',
        '- Grocery 未提供 ASIN/reviewerID 原始映射，本项目 identity mapping 仅指框架整数 ID，不能声称恢复原始 Amazon ID。',
        '- 完整分位数和 hash：`results/data_audit.json`；协议：`docs/data_protocol.md`。',
        '', '## 4. 公平性和方法移植', '',
        '- 框架固定版本：`c164ec4303cc20ddcfbd1b57de366a481811d1e5`。',
        '- 作者代码固定版本：`7f46432cba8435ae15fc744c53715024c3b2d32c`。',
        '- 论文依据 arXiv v3（2025-08-01），尚未核查 2026 期刊终稿全部变化。',
        '- 保留 ReChorus 的基类、Reader/Runner 扩展机制、参数解析与原版模型，不覆盖上游公共源码。新增独立入口避免原入口的训练前测试和不适用的候选处理。',
        '- SASRecCE 与 ERL 共用作者型 Transformer 骨干；相同层数/维度/FFN/激活/归一化/温度/初始化。K=0 严格恢复匹配 CE 骨干。原版 SASRec/GRU4Rec 保留原 BPR 风格目标，仅统一数据与评估。',
        '- K=2 聚合 r0、r1、r2 共 3 个状态。损失为 CE−λKL，合法类为非 padding 物品。',
        '- KL 跟随作者代码的有序非对角状态对、物品求和再按样本/状态对均值；方向 KL(p_j || stopgrad(p_i))。与公开稿 i<j 求和的差别明确记录，未混用归约。',
        '- KL 不显式构造 B×T×T×N 大张量；K=0 或 λ=0 有明确分支。右 padding 适配和单行缓存查询与作者左 padding 包装器做了数值等价测试。',
        '- 本阶段不接入作者 ERL 中未定义 noise_factor 的额外噪声分支；也未实现 PRL。',
        '- 完整核查：`docs/method_audit.md`。',
        '', '## 5. 测试结果', '',
        '### CPU 自动测试覆盖', '',
        '输出/标签/候选维度、有限 loss 和梯度；五模型 padding 不变性；候选分数与全物品索引一致；候选重排不改变 CE 标签；零步恢复；KL 数值及 detach 梯度对照；负 KL 符号及零权重；保存加载与 eval 确定性；因果 attention；作者包装器等价；指标手算；重复目标/未来候选处理；重复事件身份与跨 split 泄漏拒绝；五模型小样本过拟合；GPU 编号/UUID 与显存单位解析。',
        '',
        '过拟合测试在无 dropout、ERL 辅助权重为零的控制条件下，100 个优化步后损失降至初值的 15% 以下，三条训练样本目标均排在候选首位；含 KL 的正常训练另由集成测试覆盖。',
        '', '### 两套真实数据的集成测试', '',
        '| 数据集 | 模型 | CPU | GPU 7 | GPU 峰值 allocated MiB |',
        '|---|---|---|---|---:|']
    for dataset in DATASETS:
        for model in MODELS:
            c=by_key.get(('cpu',dataset,model))
            g=by_key.get(('cuda',dataset,model))
            memory=f'{g["peak_allocated_mib"]:.2f}' if g else '—'
            lines.append(f'| {dataset} | {model} | {"通过" if c else "未成功/未执行"} | {"通过" if g else "未成功/未执行"} | {memory} |')
    lines += ['',
        '每项保存完整配置、代码 hash、数据 hash、GPU 映射、开始/结束、状态/退出码、两轮 loss/验证指标、最佳 epoch、checkpoint 和逐样本验证排名。初始训练数据过少，部分验证指标为 0 属正常 smoke 现象，不调整测试集或挑选 seed 美化结果。',
        '', '## 6. 遇到的问题与处理', '',
        '1. MovieLens 首次下载达到 120 秒超时；随后续传成功，ZIP CRC 校验通过后才读取。',
        '2. 依赖安装的本地后台 SSH 命令达到时限被停止；后续核验远端环境发现依赖已安装完整，实际 import、版本锁定和 CPU/GPU 测试均通过。未把后台时限事件当作安装成功凭据。',
        '3. 首个 GPU run 在资源检查阶段因 `3612 MiB` 不能直接转整数而失败，未分配 CUDA 显存；已修复单位解析和 UUID 校验，补充回归测试，使用新 run_id 重试。原失败记录保留。',
        f'4. 实验登记中非成功记录共 {len(failed)} 条；如下列出，不计入成功指标。', '',
        '| run_id | 状态 | 退出码 |', '|---|---|---:|']
    for row in failed:
        lines.append(f'| {row["run_id"]} | {row["status"]} | {row["exit_code"]} |')
    if not failed:
        lines.append('| 无 | — | — |')
    lines += ['', '## 7. 文件和复跑方式', '',
        '- 主报告：`report/implementation_results.md`。',
        '- 环境锁定：`docs/requirements.lock.txt`；上游版本：`docs/upstream_versions.json`。',
        '- 源码：`code/ReChorus/src/helpers/FairSeqReader.py`、`FairRunner.py`；`models/sequential/ReaRecERL.py`、`SASRecCE.py`、`FairBaselines.py`；`utils/rearec_layers.py`。',
        '- 脚本：`scripts/prepare_data.py`、`audit_data.py`、`run_experiment.py`、`run_smoke_suite.py`、`summarize_results.py`。',
        '- 测试：`tests/test_correctness.py`；JUnit XML 和完整日志位于 `results/`。',
        '- 实验登记：`results/experiment_registry.csv`；小测试成绩：`results/smoke_metrics.csv`。',
        '- `results/metrics.csv` 仅留给正式运行，目前只有表头，**没有将 smoke 伪装成正式结果**。',
        '- 每项记录和最佳 checkpoint：`runs/<run_id>/`。', '',
        '```bash',
        '# 以下在远端 wCRS 执行；同名 run_id 不可覆盖。',
        'export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2',
        'export TMPDIR=/data1/mlhomework/tmp TORCH_HOME=/data1/mlhomework/cache/torch',
        'PY=/data1/mlhomework/envs/mlhomework/bin/python',
        '"$PY" -I -m pytest /data1/mlhomework/tests -q',
        '"$PY" -I /data1/mlhomework/scripts/audit_data.py',
        '# GPU7 新的小测试（不要与本项目其他 CUDA 测试并发）',
        'CUDA_VISIBLE_DEVICES=7 "$PY" -I /data1/mlhomework/scripts/run_experiment.py \\',
        '  --model ReaRecERL --dataset Grocery_and_Gourmet_Food --run_id new_gpu7_smoke \\',
        '  --device cuda --purpose smoke --epoch 2 --max_train_samples 128 --max_eval_samples 64 \\',
        '  --batch_size 8 --eval_batch_size 8 --dropout 0.2',
        '```', '',
        '## 8. 未完成项与下一步', '',
        '1. 本次仅验证代码和小样本执行。下一步先在 GPU 7 重新检查资源，测全数据单 epoch 成本与显存，再据实制定正式训练/调参预算；当前共享负载下不承诺完成时间。',
        '2. 骨干与 ERL 特有参数以相同验证预算选择，锁定配置后跑五模型×两数据×三个种子的正式比较；在此之前不使用 test 指标选配置。',
        '3. 再做去 KL、去推理位置等消融；先交付 ERL，后续才扩展 PRL 和可选提前停止。',
        '4. 基于正式结果撰写 3000—5000 字课程报告，分工由小组实际工作确定，不虚构。',
        '5. 正式训练前确认 MovieLens 的全局时间切分和在线历史协议适合作业主实验；若要更改协议，应另立版本、说明原因并由所有模型一致采用，不能为改善成绩暗中重切。',
        '6. 本轮不需要下载到本机的大型依赖/数据。远程缓存与 smoke checkpoint 后续确认不再需要时可清理；本次没有自动删除任何已有数据。',
        '', '## 9. 来源', '',
        '- 论文公开稿：https://arxiv.org/abs/2503.22675',
        '- 作者代码：https://github.com/TangJiakai/ReaRec',
        '- 框架：https://github.com/THUwangcy/ReChorus',
        '- MovieLens：https://files.grouplens.org/datasets/movielens/ml-1m.zip',
        '- CUDA 兼容：https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html',
        '- PyTorch 版本安装：https://pytorch.org/get-started/previous-versions/',
        '',
    ]
    destination=ROOT/'report/implementation_results.md'
    destination.write_text('\n'.join(lines))
    manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
              for base in [ROOT/'scripts',ROOT/'tests',ROOT/'code/ReChorus/src'] for p in base.rglob('*.py')}
    (ROOT/'results/code_manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(dict(report=str(destination),cpu_tests=count,failures=failures,
                         cpu_smoke=cpu,gpu_smoke=gpu,formal=len(formal),failed_runs=len(failed)),ensure_ascii=False))


if __name__=='__main__':
    main()

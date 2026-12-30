"""Report full-data cost pilot separately from smoke tests and formal results."""
import argparse
import csv
import datetime
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT=Path('/data1/mlhomework')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--plan',default=str(ROOT/'configs/stage3_cost_pilot_20261015.json'))
    args=parser.parse_args()
    plan=json.loads(Path(args.plan).read_text())
    audit=json.loads((ROOT/'results/data_audit.json').read_text())
    rows=[]
    for entry in plan['runs']:
        run=ROOT/'runs'/entry['run_id']
        state_path=run/'status.json'
        state=json.loads(state_path.read_text()) if state_path.exists() else dict(status='planned',exit_code=None)
        row={key:entry[key] for key in ['run_id','model','dataset']}
        row.update(status=state['status'],exit_code=state.get('exit_code'))
        if state['status']=='succeeded':
            if state['exit_code']!=0:
                raise ValueError('Successful state has nonzero exit code')
            metrics=json.loads((run/'metrics.json').read_text())
            config=state['config']
            assert config['purpose']=='pilot' and config['device']=='cuda'
            assert metrics['subset'] is False and 'test' not in metrics
            assert len(metrics['epochs'])==1 and metrics['best_epoch']==1
            assert config['batch_size']==plan['batch_size'] and config['eval_batch_size']==plan['eval_batch_size']
            assert config['history_max']==50 and config['seed']==42
            for phase in ['train','dev','test']:
                assert metrics['sample_counts'][phase]==audit[entry['dataset']]['splits'][phase]['usable']
            epoch=metrics['epochs'][0]
            assert all(math.isfinite(value) for value in epoch['dev'].values())
            row.update(train_seconds=epoch['train_seconds'],dev_seconds=epoch['validation_seconds'],
                       total_wall_seconds=state['elapsed_seconds'],loss=epoch['loss'],
                       checkpoint_mib=metrics['checkpoint_bytes']/2**20,
                       peak_allocated_mib=metrics['peak_allocated_mib'],
                       peak_reserved_mib=metrics['peak_reserved_mib'],parameters=metrics['parameters'],
                       dev_ndcg10=metrics['dev']['NDCG@10'],dev_hr10=metrics['dev']['HR@10'],
                       dev_ndcg20=metrics['dev']['NDCG@20'],dev_hr20=metrics['dev']['HR@20'],
                       train_samples=metrics['sample_counts']['train'],dev_samples=metrics['sample_counts']['dev'],
                       gpu_start=state['gpu'],gpu_end=state.get('gpu_end',''))
        rows.append(row)
    fields=sorted(set().union(*(row.keys() for row in rows)))
    with (ROOT/'results/pilot_metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader();writer.writerows(rows)
    registry=[]
    for state_path in sorted((ROOT/'runs').glob('*/status.json')):
        state=json.loads(state_path.read_text())
        cfg=state['config']
        metrics_path=state_path.parent/'metrics.json'
        has_test=metrics_path.exists() and 'test' in json.loads(metrics_path.read_text())
        registry.append(dict(run_id=state_path.parent.name,status=state['status'],exit_code=state['exit_code'],
                             purpose=cfg['purpose'],model=cfg['model'],dataset=cfg['dataset'],
                             device=cfg['device'],seed=cfg['seed'],test_evaluated=has_test))
    # Read prior generated registry before replacing it; never touch raw per-run records.
    registry_path=ROOT/'results/experiment_registry.csv'
    if registry_path.exists():
        list(csv.DictReader(registry_path.open()))
    with registry_path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(registry[0]))
        writer.writeheader();writer.writerows(registry)
    succeeded=[row for row in rows if row['status']=='succeeded']
    budget=dict(status='complete' if len(succeeded)==len(rows) else 'partial',
                measured_runs=len(succeeded),planned_runs=len(rows),batch_size=plan['batch_size'],
                eval_batch_size=plan['eval_batch_size'],physical_gpu=7,
                conditions='Shared RTX3090; FP32; no gradient accumulation; all runs single full epoch; no test.')
    lines=['# 阶段 3：全数据预实验与计算预算','',
           '生成时间：'+datetime.datetime.now().astimezone().isoformat(timespec='seconds'),'',
           f'当前完整单轮预实验 **{len(succeeded)}/{len(rows)} 成功**。尚未形成正式比较，也未开始 PRL。',
           '', '## 1. 本阶段执行边界','',
           '- 沿用最新授权：仅物理 GPU 7；GPU 6 及 0—5 未使用，不终止其他任务。',
           '- GPU 7 上仍有其他项目训练，起始剩余约 3.6GiB。全部运行串行，继续使用 5.5% 的 PyTorch 分配器上限和 1800MiB 余量门槛。',
           '- 先通过完整形状显存预检查：batch64、历史50、catalog8713，K=0/2/4 均通过；峰值 allocated 88.13/116.91/144.03MiB，进程显存快照 422/454/508MiB。后者不是持续采样峰值。',
           '- 每项使用全量训练与验证数据，FP32，batch64 / eval_batch128，embedding64，Transformer 2层2头、匹配 FFN256，历史50；无梯度累积，等效 batch=64。',
           '- 固定 seed42、学习率0.001、dropout0.2；CE温度0.07；ERL追加K=2、KL权重0.05。这些是预实验起点，不是验证选出的最优配置。',
           '- 五模型×两数据各1 epoch；只查看 dev，不评价 test。每个训练 epoch 处理107211条 Grocery 或562699条 MovieLens监督样本；完整验证分别14681和2589条。',
           '- 新增 pilot/tune 阶段标签，禁止这些阶段截取样本或调用测试评价；运行中保存进度、PID、退出码、样本数与资源记录。',
           '', '## 2. 实测成本（仅当前共享负载）','',
           '| 数据集 | 模型 | 状态 | 训练秒/epoch | 验证秒/epoch | 峰值 allocated MiB | checkpoint MiB |',
           '|---|---|---|---:|---:|---:|---:|']
    for row in rows:
        short='Grocery' if row['dataset'].startswith('Grocery') else 'MovieLens'
        vals=[f'{row[key]:.2f}' if key in row else '—' for key in ['train_seconds','dev_seconds','peak_allocated_mib','checkpoint_mib']]
        lines.append('| '+' | '.join([short,row['model'],row['status']]+vals)+' |')
    lines += ['',
        '训练耗时包含该 epoch 的负采样/加载/优化及同步，第一轮也包含优化器初始化。单独验证耗时覆盖完整 dev；整次运行 wall time 另含 Reader/模型初始化、checkpoint 和最终重新验证，详见 CSV。',
        '**此表不用于声称模型速度优势**：没有独占GPU，也没有标准化独占预热基准；后续负载变化、序列长度分布和训练收敛均会改变实际耗时。显存 allocated/reserved 不含全部 CUDA 上下文开销。',
        '', '## 3. 30个正式运行的条件性预算','']
    if len(succeeded)==len(rows):
        epoch_total=sum(row['train_seconds']+row['dev_seconds'] for row in succeeded)
        first_total=sum(row['total_wall_seconds'] for row in succeeded)
        budget.update(sum_ten_epoch_seconds=epoch_total,sum_ten_run_wall_seconds=first_total,scenarios={})
        lines += ['假设仍使用本轮配置和 batch，且每个 epoch 与本次单轮成本相同，则“五模型×两数据×三种子”的串行预算为：','',
                  '| 每次运行执行的 epoch 数 | 30个运行的估算 GPU7 占用时长 |', '|---:|---:|']
        for epochs in [20,50,100]:
            hours=3*(first_total+(epochs-1)*epoch_total)/3600
            budget['scenarios'][str(epochs)]=dict(serial_hours=hours)
            lines.append(f'| {epochs} | 约 {hours:.2f} 小时 |')
        lines += ['',
                  '计算式：3×[十项单轮总 wall time+(E−1)×十项(训练+验证)]。这是条件性外推，**不是完成时间承诺**；未计入调参、正式最终test、失败重试、PRL和消融，后续保存checkpoint频率的额外小开销也未逐项估计。提前停止可能缩短时长，GPU竞争可能延长时长。',
                  '在启动整批正式运行前，应先确认可接受预算；如预算过大，可优先测更大 batch 的显存及收敛行为、缩小搜索，而不是擅用其他GPU或牺牲评估正确性。']
    else:
        lines += ['尚未完成所有模型/数据的实测，暂不发布完整30运行预算，也不根据局部结果伪造其余模型耗时。']
    if len(succeeded)==len(rows):
        base_cost=2*sum(row['total_wall_seconds']+9*(row['train_seconds']+row['dev_seconds'])
                        for row in succeeded if row['model']!='ReaRecERL')/3600
        erl_cost=2*sum(row['total_wall_seconds']+9*(row['train_seconds']+row['dev_seconds'])
                       for row in succeeded if row['model']=='ReaRecERL')/3600
        budget['tuning_proposal']=dict(status='not_launched_pending_user_budget',runs=20,
                                      max_epochs=10,backbone_hours=base_cost,erl_hours=erl_cost,
                                      estimated_serial_hours=base_cost+erl_cost)
        lines += ['', '### 有限调参提案（未启动）', '',
                  f'建议四个基础模型在两数据集各试2个学习率，共16运行；随后ERL继承对应SASRecCE骨干，比较2个KL权重，共4运行。每项最多10轮、patience5、seed42，仅看dev。',
                  f'按本轮成本估算：基础筛选约{base_cost:.2f}小时，ERL筛选约{erl_cost:.2f}小时，合计约**{base_cost+erl_cost:.2f}小时**。共享负载和收敛变化可能改变耗时，此数不是保证或硬性截止。',
                  '候选和来源已记录在 `configs/stage3_tuning_proposal_20261015.json` 与 `docs/next_tuning_proposal.md`；等待用户确认预算，不自动启动。十轮仅作筛选，最终正式轮数应再看学习曲线决定。']
    tests=ROOT/'results/kl_stability_all_tests.xml'
    if tests.exists():
        root=ET.parse(tests).getroot()
        suites=root.findall('testsuite') if root.tag=='testsuites' else [root]
        count=sum(int(x.attrib.get('tests',0)) for x in suites)
        failures=sum(int(x.attrib.get('failures',0))+int(x.attrib.get('errors',0)) for x in suites)
        lines += ['', '## 4. 正确性回归与预实验指标','',
                  f'当前 CPU 自动测试：**{count-failures}/{count} 通过**。包含阶段边界、极端logits、概率下溢及float64参考梯度的回归检查。',
                  '单轮验证分数保存在 `results/pilot_metrics.csv`，只作为流程/学习信号检查；不能用一轮结果宣布方法优劣，也没有据此反复查看测试集或更换seed。']
    failure_path=ROOT/'results/kl_failure_replay.json'
    if failure_path.exists():
        failure=json.loads(failure_path.read_text())
        lines += ['', '### 原批次失败与数值修复', '',
            '原十项计划有9项成功，MovieLens ERL在第1369批非有限梯度失败，调度器按设计停止。追加诊断运行重现该错误；没有发生OOM。',
            '实际失败批次的logits全部有限，但softmax有概率下溢为零。原F.kl_div对概率目标的梯度包含不稳定的log(0)路径，损失仍有限而梯度NaN。',
            f'保存批次回放：旧KL={failure["original_value"]}，新KL={failure["stable_value"]}；旧梯度非有限元素{failure["nonfinite_old_gradient_count"]}个，新梯度全部有限。',
            '修复采用 exp(log_softmax_j)×(log_softmax_j−stopgrad(log_softmax_i))，不改变方向、负号、权重、温度或学习率。正常区间与作者实现的数值/梯度对照仍通过；没有裁剪概率、跳过异常批次或静默调参。',
            '合并成本表使用8个原非ERL预实验和2个稳定KL的ERL重跑；两套ERL均重跑以避免混用数值实现。原计划/原失败/诊断失败原样保留，重跑用新run_id。',
            '这一修复处理概率下溢，不保证负KL目标在多epoch下必然稳定或提高推荐效果。后续调参仍需监测CE、KL和梯度，不以总目标降低代替准确率。']
    lines += ['', '## 5. 下一步与未完成范围','',
              '1. 先依据实测预算确定允许的总训练时间和 batch；不直接无上限启动30项正式运行。',
              '2. 先用验证集调基础骨干（相近搜索预算），再在固定匹配骨干上选择ERL的K/辅助权重；记录全部试验，而非只保留最好结果。',
              '3. 每个数据集锁定配置后，再跑42/43/44三个种子并只在最终checkpoint上评价test。本轮一epoch pilot不算正式完成，也不能当成完整多epoch运行复用。',
              '4. ERL主结果完成后做去KL/去推理位置消融，再扩展PRL；暂不实施提前停止或GNN。',
              '5. 理论分析草稿在 `docs/理论分析草稿.md`，没有虚构正式实验结果或小组分工。',
              '', '## 6. 产物与恢复','',
              '- 原计划：`configs/stage3_cost_pilot_20261015.json`；修复重跑：`configs/stage3_erl_stable_retry_20261015.json`；合并汇总：`configs/stage3_cost_combined_20261015.json`。',
              '- 调度：`scripts/run_cost_pilot.py`；显存检查：`scripts/check_gpu_budget.py`。',
              '- 当前报告生成器：`scripts/summarize_cost_pilot.py`。',
              '- 成本与验证记录：`results/pilot_metrics.csv`；结构化预算：`results/stage3_budget.json`。',
              '- 状态/子进程PID：`results/stage3_cost_suite_*.json`；每项日志在 `results/pilot_*.log`。',
              '- 全部阶段的实验登记：`results/experiment_registry.csv`；正式表仍为 `results/metrics.csv`，没有把pilot或smoke填入正式表。',
              '- 每项 `runs/<run_id>/` 含 status.json、progress.json、epochs.jsonl、metrics.json、best.pt、dev_ranks.json。',
              '- 本阶段修改前的入口/Runner副本：`docs/stage3_source_before_20261015/`；上游公共源码仍未覆盖。',
              '- 原始交接：`/home/ccguest/wangxr/tmp/CRS-20261014-224235.md`；其中“尚未实施”的历史状态已由本轮实际产物更新，后续应结合本报告而非重复建环境。','']
    (ROOT/'results/stage3_budget.json').write_text(json.dumps(budget,indent=2))
    report=ROOT/'report/stage3_cost_pilot_results.md'
    if report.exists():report.read_text()
    report.write_text('\n'.join(lines))
    print(json.dumps(dict(report=str(report),budget=budget),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()

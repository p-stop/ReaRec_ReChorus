"""Aggregate only complete locked formal runs; never choose by test score."""
import csv
import datetime
import hashlib
import io
import json
from pathlib import Path
import statistics

METRICS = ['NDCG@10', 'HR@10', 'NDCG@20', 'HR@20']


def atomic_text(path, text):
    temp = path.with_name(path.name+'.tmp')
    temp.write_text(text)
    temp.replace(path)


def csv_text(rows, fields):
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=fields, extrasaction='ignore')
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def summarize(directory, suite, root=Path('/data1/mlhomework')):
    entries = suite['runs']
    if len(entries) != 30 or any(e['status'] != 'succeeded' or e['exit_code'] != 0 for e in entries):
        raise ValueError('All 30 runs must succeed before aggregation')
    rows = []
    grouped = {}
    for entry in entries:
        cfg, m = entry['config'], entry['metrics']
        key = cfg['dataset']+'/'+cfg['model']
        grouped.setdefault(key, []).append(entry)
        row = dict(run_id=entry['run_id'], status=entry['status'], exit_code=entry['exit_code'],
                   purpose=cfg['purpose'], dataset=cfg['dataset'], model=cfg['model'], seed=cfg['seed'],
                   device=cfg['device'], lr=cfg['lr'], kl_weight=cfg.get('kl_weight', ''),
                   epochs=len(m['epochs']), best_epoch=m['best_epoch'], hit_epoch_cap=len(m['epochs'])==50,
                   best_at_cap=m['best_epoch']==50, parameters=m['parameters'],
                   train_samples=m['sample_counts']['train'], dev_samples=m['sample_counts']['dev'],
                   test_samples=m['sample_counts']['test'], test_evaluated=True,
                   elapsed_seconds=entry['elapsed_seconds'],
                   training_seconds=sum(e['train_seconds'] for e in m['epochs']),
                   validation_seconds=sum(e['validation_seconds'] for e in m['epochs']),
                   peak_allocated_mib=m['peak_allocated_mib'], peak_reserved_mib=m['peak_reserved_mib'],
                   checkpoint_bytes=m['checkpoint_bytes'])
        for phase in ['dev', 'test']:
            row.update({phase+'_'+k.lower().replace('@',''):m[phase][k] for k in METRICS})
        rows.append(row)
    if len(grouped) != 10:
        raise ValueError('Expected ten model/dataset combinations')
    summary = {}
    for key, group in grouped.items():
        if sorted(e['config']['seed'] for e in group) != [42,43,44]:
            raise ValueError('Missing or duplicate seed')
        summary[key] = dict(n=3, test={metric:dict(mean=statistics.mean(e['metrics']['test'][metric] for e in group),
                            sample_std=statistics.stdev(e['metrics']['test'][metric] for e in group)) for metric in METRICS},
                            best_epochs=[e['metrics']['best_epoch'] for e in group],
                            epochs=[len(e['metrics']['epochs']) for e in group],
                            wall_seconds=sum(e['elapsed_seconds'] for e in group),
                            parameters=group[0]['metrics']['parameters'])
    comparisons = {}
    for dataset in ['Grocery_and_Gourmet_Food', 'MovieLens_1M']:
        erl = {e['config']['seed']:e for e in grouped[dataset+'/ReaRecERL']}
        base = {e['config']['seed']:e for e in grouped[dataset+'/SASRecCE']}
        comparisons[dataset] = {}
        for metric in METRICS:
            deltas = [erl[s]['metrics']['test'][metric]-base[s]['metrics']['test'][metric] for s in [42,43,44]]
            baseline_mean = summary[dataset+'/SASRecCE']['test'][metric]['mean']
            comparisons[dataset][metric] = dict(paired_seed_deltas=deltas, mean_delta=statistics.mean(deltas),
                  sample_std_delta=statistics.stdev(deltas), relative_percent=statistics.mean(deltas)/baseline_mean*100 if baseline_mean else None)
    output = dict(suite_id=suite['suite_id'], generated=datetime.datetime.now().astimezone().isoformat(),
                  n_runs=30, aggregates=summary, comparisons_erl_vs_sasrecce=comparisons,
                  total_run_wall_hours=sum(r['elapsed_seconds'] for r in rows)/3600,
                  total_epochs=sum(r['epochs'] for r in rows), hit_cap=sum(r['hit_epoch_cap'] for r in rows),
                  best_at_cap=sum(r['best_at_cap'] for r in rows),
                  note='三种子样本标准差(ddof=1)；配对差仅描述性，不作显著性断言。wall含共享负载，不是独占延迟。')
    lines = ['# 正式实验完整结果汇总', '', f'批次：{suite["suite_id"]}；30/30成功；三种子42/43/44。', '',
             '所有超参数在test之前锁定，只以dev NDCG@10选择checkpoint。以下为测试集三种子均值±样本标准差（ddof=1）。', '',
             '| 数据/模型 | NDCG@10 | HR@10 | NDCG@20 | HR@20 |', '|---|---:|---:|---:|---:|']
    for key, group in summary.items():
        cells = [f'{group["test"][m]["mean"]:.6f} ± {group["test"][m]["sample_std"]:.6f}' for m in METRICS]
        lines.append('| '+key+' | '+' | '.join(cells)+' |')
    lines += ['', '## 匹配骨干对照（ERL−SASRecCE）', '', '| 数据 | NDCG@10绝对差 | 相对差 | 三个配对种子差 |', '|---|---:|---:|---|']
    for dataset, comp in comparisons.items():
        v=comp['NDCG@10']; relative='未定义' if v['relative_percent'] is None else f'{v["relative_percent"]:+.2f}%'
        lines.append(f'| {dataset} | {v["mean_delta"]:+.6f} | {relative} | {v["paired_seed_deltas"]} |')
    lines += ['', '三种子不能支持强显著性结论；相对增益分母为SASRecCE三种子均值。未做去KL/去推理位置消融，因此不能拆分额外计算与正则贡献。', '',
              '## 轮数与资源', '', f'总训练{output["total_epochs"]}轮；{output["hit_cap"]}/30跑到50轮上限，{output["best_at_cap"]}/30最佳在第50轮。总子任务wall {output["total_run_wall_hours"]:.2f}小时，不包含队列检查/报告处理。', '',
              '| 数据/模型 | 实际轮数（种子42/43/44） | 最佳轮 | 参数量 | 三次wall小时 |', '|---|---|---|---:|---:|']
    for key, group in summary.items():
        lines.append(f'| {key} | {group["epochs"]} | {group["best_epochs"]} | {group["parameters"]} | {group["wall_seconds"]/3600:.3f} |')
    lines += ['', '仅GPU7，FP32、batch64、eval128、CPU2线程、worker0。PyTorch峰值不含完整CUDA上下文。共享负载下wall不用于宣称推断加速。', '',
              '## 完整逐次结果', '', '| run_id | 最佳轮 | test NDCG@10 | test HR@10 | test NDCG@20 | test HR@20 |', '|---|---:|---:|---:|---:|---:|']
    for row in rows:
        lines.append(f'| {row["run_id"]} | {row["best_epoch"]} | {row["test_ndcg10"]:.8f} | {row["test_hr10"]:.8f} | {row["test_ndcg20"]:.8f} | {row["test_hr20"]:.8f} |')
    lines += ['', '## 可复核产物', '', '每次runs/<run_id>保存配置/状态、逐轮loss与CE/KL、checkpoint、dev/test逐样本排名和四指标。调度器独立从排名复算dev/test四指标，验证完整样本数、最早最佳轮与patience，并在汇总前复核所有30项。', '',
              '本文件是实验结果附录，不替代3000—5000字课程报告。PRL、消融、自适应推理提前停止未执行；小组实际分工需据实填写。']
    metrics_csv = csv_text(rows, list(rows[0]))
    global_metrics = root/'results/metrics.csv'
    if hashlib.sha256(global_metrics.read_bytes()).hexdigest() != suite['previous_metrics_sha256']:
        raise RuntimeError('Refusing to overwrite modified global results')
    previous = global_metrics.read_text()
    if len(previous.strip().splitlines()) != 1:
        raise RuntimeError('Global formal results are not empty')
    atomic_text(directory/'summary.json', json.dumps(output, ensure_ascii=False, indent=2))
    atomic_text(directory/'summary.md', '\n'.join(lines)+'\n')
    atomic_text(directory/'metrics.csv', metrics_csv)
    atomic_text(directory/'global_metrics_before.csv', previous)
    atomic_text(global_metrics, metrics_csv)
    # Preserve all historical registry rows and append the approved formal runs.
    registry = root/'results/experiment_registry.csv'
    old_rows = list(csv.DictReader(io.StringIO(registry.read_text()))) if registry.exists() else []
    if {r['run_id'] for r in old_rows} & {r['run_id'] for r in rows}:
        raise RuntimeError('Formal run already registered')
    fields = ['run_id','status','exit_code','purpose','model','dataset','device','seed','test_evaluated']
    atomic_text(directory/'experiment_registry_before.csv', registry.read_text() if registry.exists() else '')
    atomic_text(registry, csv_text(old_rows+rows, fields))
    return output

"""Locked formal queue: 30 fresh runs, GPU7 only, one final test per run."""
import argparse
import csv
import datetime
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import traceback

ROOT = Path('/data1/mlhomework')
PYTHON = ROOT / 'envs/mlhomework/bin/python'
MODELS = ['SASRec', 'GRU4Rec', 'SASRecCE', 'GRU4RecCE', 'ReaRecERL']
DATASETS = ['Grocery_and_Gourmet_Food', 'MovieLens_1M']
SEEDS = [42, 43, 44]
GPU_UUID = 'GPU-69cf55d7-a502-584f-4500-24afefc33238'


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')


def atomic_text(path, text):
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(text)
    temp.replace(path)


def atomic_json(path, value):
    atomic_text(path, json.dumps(value, indent=2, ensure_ascii=False))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_config(config):
    fixed = dict(purpose='formal', device='cuda', epoch=50, early_stop=10,
                 batch_size=64, eval_batch_size=128, history_max=50, emb_size=64,
                 dropout=.2, threads=2, num_workers=0, l2=0., topk='10,20',
                 main_metric='NDCG@10', test_all=1, test_epoch=-1, buffer=0,
                 evaluate_test=True)
    if any(config.get(k) != v for k, v in fixed.items()):
        raise ValueError('Formal configuration exceeds approved scope')
    if config.get('seed') not in SEEDS or config.get('model') not in MODELS or config.get('dataset') not in DATASETS:
        raise ValueError('Unexpected model/dataset/seed')
    if 'max_train_samples' in config or 'max_eval_samples' in config or any(v is None for v in config.values()):
        raise ValueError('Truncated or unresolved configuration')


def build_plan(proposal, selections, suite_id):
    if not proposal.get('approved') or not proposal.get('authorization_quote'):
        raise ValueError('Explicit approval is required')
    if (proposal.get('runs'), proposal.get('gpu'), proposal.get('seeds'),
        proposal.get('max_epochs'), proposal.get('patience')) != (30, 7, SEEDS, 50, 10):
        raise ValueError('Unexpected approved budget')
    if proposal.get('gpu_uuid') != GPU_UUID or proposal.get('prl') or proposal.get('ablations') or proposal.get('automatic_retries'):
        raise ValueError('Unexpected hardware or additional stage')
    expected_keys = {d + '/' + m for d in DATASETS for m in MODELS}
    if set(selections) != expected_keys or set(proposal['configurations']) != expected_keys:
        raise ValueError('Need exactly ten locked selections')
    entries = []
    for dataset in DATASETS:
        for model in MODELS:
            key = dataset + '/' + model
            selected = selections[key]
            template = dict(selected['config'], purpose='formal', epoch=50, early_stop=10, seed=42)
            if proposal['configurations'][key] != template:
                raise ValueError('Proposal differs from dev-selected configuration: ' + key)
            if model == 'ReaRecERL':
                parent = selections[dataset + '/SASRecCE']['config']
                expected = dict(parent, model='ReaRecERL', reason_step=2, kl_weight=selected['config']['kl_weight'])
                if selected['config'] != expected:
                    raise ValueError('ERL shared configuration mismatch')
            for seed in SEEDS:
                config = dict(template, seed=seed, evaluate_test=True)
                validate_config(config)
                run_id = f'{suite_id}_{len(entries)+1:02d}_{model}_{dataset}_s{seed}'
                entries.append(dict(run_id=run_id, status='planned', config=config,
                                    selected_from=selected['run_id']))
    return entries


def validate_plan(suite):
    expected = build_plan(suite['approved_proposal'], suite['locked_selections'], suite['suite_id'])
    if len(suite['runs']) != len(expected):
        raise ValueError('Changed run count')
    for entry, original in zip(suite['runs'], expected):
        if any(entry.get(k) != original[k] for k in ['run_id', 'config', 'selected_from']):
            raise ValueError('Locked run plan changed')


def make_command(entry):
    validate_config(entry['config'])
    run_id = entry['run_id']
    if not run_id or '/' in run_id or run_id.startswith('.'):
        raise ValueError('Invalid run_id')
    command = [str(PYTHON), '-I', str(ROOT / 'scripts/run_experiment.py'), '--run_id', run_id]
    for key, value in entry['config'].items():
        command.append('--' + key)
        if key != 'evaluate_test':
            command.append(str(value))
    return command


def verify_artifacts(entry, returncode, root=None):
    root = ROOT if root is None else root
    directory = root / 'runs' / entry['run_id']
    state = json.loads((directory / 'status.json').read_text())
    if returncode != 0 or state['exit_code'] != 0 or state['status'] != 'succeeded':
        raise RuntimeError('Child did not succeed: ' + state['status'])
    metrics = json.loads((directory / 'metrics.json').read_text())
    config = state['config']
    if any(config.get(k) != v for k, v in entry['config'].items()):
        raise RuntimeError('Actual configuration mismatch')
    if metrics['subset'] or config.get('max_train_samples', 0) or config.get('max_eval_samples', 0):
        raise RuntimeError('Partial data forbidden')
    if not state.get('gpu', '').startswith('7,') or GPU_UUID not in state['gpu']:
        raise RuntimeError('Wrong GPU identity')
    audit = json.loads((root / 'results/data_audit.json').read_text())[config['dataset']]
    for phase in ['train', 'dev', 'test']:
        if metrics['sample_counts'][phase] != state['sample_counts'][phase] or metrics['sample_counts'][phase] != audit['splits'][phase]['usable']:
            raise RuntimeError('Sample count mismatch: ' + phase)
    epochs = metrics['epochs']
    on_disk = [json.loads(line) for line in (directory / 'epochs.jsonl').read_text().splitlines()]
    if epochs != on_disk or not 1 <= len(epochs) <= 50 or [e['epoch'] for e in epochs] != list(range(1, len(epochs)+1)):
        raise RuntimeError('Invalid epoch record')
    best, stale, best_index = -math.inf, 0, None
    for i, epoch in enumerate(epochs):
        values = [epoch['loss'], *epoch['dev'].values(), *epoch.get('loss_components', {}).values()]
        if not all(math.isfinite(v) for v in values):
            raise RuntimeError('Nonfinite loss or metric')
        score = epoch['dev']['NDCG@10']
        if score > best:
            best, stale, best_index = score, 0, i
        else:
            stale += 1
        if stale >= 10 and i != len(epochs)-1:
            raise RuntimeError('Training continued after declared patience')
        if config['model'] == 'ReaRecERL':
            c = epoch['loss_components']
            if not math.isclose(epoch['loss'], c['ce']-config['kl_weight']*c['kl'], rel_tol=1e-6, abs_tol=2e-6):
                raise RuntimeError('CE/KL telemetry mismatch')
    if len(epochs) < 50 and stale != 10:
        raise RuntimeError('Stopped before budget without patience')
    if metrics['best_epoch'] != best_index+1:
        raise RuntimeError('Best checkpoint or stable tie mismatch')
    for key, value in metrics['dev'].items():
        if not math.isclose(value, epochs[best_index]['dev'][key], rel_tol=1e-7, abs_tol=1e-9):
            raise RuntimeError('Reloaded checkpoint metric mismatch')
    progress = json.loads((directory / 'progress.json').read_text())
    if progress['epoch'] != len(epochs) or progress['samples'] != metrics['sample_counts']['train'] or progress['batch'] != progress['batches']:
        raise RuntimeError('Incomplete final training epoch')
    if (directory / 'best.pt').stat().st_size != metrics['checkpoint_bytes'] or metrics['checkpoint_bytes'] <= 0:
        raise RuntimeError('Missing or changed checkpoint')
    for phase in ['dev', 'test']:
        ranks = json.loads((directory / (phase+'_ranks.json')).read_text())
        rr = ranks['rank']
        if len(rr) != metrics['sample_counts'][phase] or len(rr) != len(ranks['user_id']) or any(type(r) is not int or not 1 <= r <= audit['items'] for r in rr):
            raise RuntimeError('Invalid ' + phase + ' ranking data')
        expected_keys = {name+'@'+str(k) for name in ['NDCG', 'HR'] for k in [10, 20]}
        if set(metrics[phase]) != expected_keys:
            raise RuntimeError('Missing ranking metrics')
        for k in [10, 20]:
            ndcg = sum(1/math.log2(r+1) if r <= k else 0 for r in rr)/len(rr)
            hr = sum(r <= k for r in rr)/len(rr)
            for name, value in [('NDCG', ndcg), ('HR', hr)]:
                if not math.isclose(metrics[phase][name+'@'+str(k)], value, rel_tol=1e-7, abs_tol=1e-9):
                    raise RuntimeError('Independent rank recomputation mismatch')
    return state, metrics


def report(directory, suite):
    completed = sum(e['status'] == 'succeeded' for e in suite['runs'])
    lines = ['# 正式实验进度', '', f'更新时间：{now()}；状态：{suite["status"]}；成功{completed}/30；调度PID：{suite.get("pid")}', '',
             '用户已批准30运行/最多50轮/patience10，直至完整实验报告；仅GPU7，seed42/43/44，配置预先锁定。每次从头训练，最终dev最佳checkpoint只评价一次test；不根据test改参，不扩展PRL/消融/GNN。', '',
             '| 运行 | 数据 | 模型 | seed | 状态 | 已跑轮 | 最佳轮 |', '|---|---|---|---:|---|---:|---:|']
    for entry in suite['runs']:
        cfg, metric = entry['config'], entry.get('metrics', {})
        lines.append(f'| {entry["run_id"]} | {cfg["dataset"]} | {cfg["model"]} | {cfg["seed"]} | {entry["status"]} | {len(metric.get("epochs", []))} | {metric.get("best_epoch", "")} |')
    if suite.get('error'):
        lines += ['', '## 异常', '', '```text', suite['error'], '```']
    lines += ['', '## 恢复边界', '',
              '- ssh wCRS；/data1/mlhomework；环境envs/mlhomework。先读本目录status.json，核对PID命令行与当前run进度，不重复启动。',
              '- 队列脱离网页会话，观察器退出不停止远端训练。冻结代码/数据，每项前核对hash；运行中不改源码。',
              '- 失败保留全部记录并停止队列，无自动重试或resume。不可直接重新执行本目录；修复后需新计划，不得依据test调参。',
              '- 全部成功后读取summary.json/summary.md、metrics.csv并复核，撰写3000—5000字中文课程报告，完整披露局限及真实分工未知，不伪造。',
              '- 不用旧summarize_results.py汇总正式结果（它是历史smoke报告生成器，字段不足）。',
              '- 交接及最终报告复制到/home/ccguest/wangxr；未经明确要求不提供下载链接。']
    atomic_text(directory/'report.md', '\n'.join(lines)+'\n')
    atomic_text(directory/'handoff.md', '# 正式阶段交接\n\n'+'\n'.join(lines)+'\n')


def finalize(directory, suite):
    spec = importlib.util.spec_from_file_location('formal_summary', ROOT/'scripts/summarize_formal.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.summarize(directory, suite, root=ROOT)


def stop_signal(signum, frame):
    raise KeyboardInterrupt('scheduler signal ' + str(signum))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', required=True)
    args = parser.parse_args()
    directory = Path(args.directory).resolve()
    if directory.parent != ROOT/'formal':
        raise ValueError('Unexpected formal directory')
    # Same project lock as the tuning queue; no simultaneous use of GPU7.
    lock = (ROOT/'tmp/tuning_gpu7.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    suite = json.loads((directory/'status.json').read_text())
    if suite['status'] != 'planned' or any(e['status'] != 'planned' for e in suite['runs']):
        raise ValueError('Queue cannot be started twice')
    validate_plan(suite)
    if any((ROOT/'runs'/e['run_id']).exists() for e in suite['runs']):
        raise ValueError('Formal run directories must be new')
    suite.update(status='running', pid=os.getpid(), started=now())
    child = None
    code = 0
    def save():
        suite['updated'] = now()
        atomic_json(directory/'status.json', suite)
        report(directory, suite)
    signal.signal(signal.SIGTERM, stop_signal)
    signal.signal(signal.SIGINT, stop_signal)
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='7', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2',
               TMPDIR=str(ROOT/'tmp'), TORCH_HOME=str(ROOT/'cache/torch'), CUDA_CACHE_PATH=str(ROOT/'cache/cuda'),
               TRITON_CACHE_DIR=str(ROOT/'cache/triton'), XDG_CACHE_HOME=str(ROOT/'cache/xdg'))
    try:
        save()
        for entry in suite['runs']:
            validate_plan(suite)
            if shutil.disk_usage(ROOT).free < 5*2**30:
                raise RuntimeError('Insufficient project disk space')
            for rel, expected in suite['manifest'].items():
                if digest(ROOT/rel) != expected:
                    raise RuntimeError('Frozen code/data changed: '+rel)
            command = make_command(entry)
            entry.update(status='running', started=now(), command=command)
            log = directory/(entry['run_id']+'.log')
            with log.open('x') as output:
                child = subprocess.Popen(command, cwd=ROOT/'scripts', env=env, stdin=subprocess.DEVNULL,
                                         stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
                entry.update(pid=child.pid, log=str(log)); save()
                print(json.dumps(dict(event='started', run_id=entry['run_id'], pid=child.pid)), flush=True)
                returncode = child.wait()
                child = None
            entry.update(exit_code=returncode, ended=now())
            try:
                state, metrics = verify_artifacts(entry, returncode)
            except Exception:
                p = ROOT/'runs'/entry['run_id']/'status.json'
                state = json.loads(p.read_text()) if p.exists() else {}
                entry['status'] = state.get('status', 'failed')
                if entry['status'] == 'succeeded':
                    entry['status'] = 'verification_failed'
                raise
            entry.update(status='succeeded', metrics=metrics, elapsed_seconds=state['elapsed_seconds'])
            save()
            print(json.dumps(dict(event='succeeded', run_id=entry['run_id'], epochs=len(metrics['epochs']), best_epoch=metrics['best_epoch'])), flush=True)
        # Recheck every artifact and frozen file before publishing aggregate results.
        for rel, expected in suite['manifest'].items():
            if digest(ROOT/rel) != expected:
                raise RuntimeError('Frozen code/data changed at finalization: '+rel)
        for entry in suite['runs']:
            verify_artifacts(entry, entry['exit_code'])
        finalize(directory, suite)
        suite['status'] = 'succeeded'
    except BaseException as error:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        suite['status'] = 'cancelled' if isinstance(error, KeyboardInterrupt) else 'stopped_on_failure'
        suite['error'] = traceback.format_exc()
        for entry in suite['runs']:
            if entry['status'] == 'running':
                entry['status'] = 'interrupted'
        code = 130 if isinstance(error, KeyboardInterrupt) else 1
        print(suite['error'], file=sys.stderr, flush=True)
    finally:
        suite.update(exit_code=code, ended=now())
        save()
        print(json.dumps(dict(event='terminal', status=suite['status'], exit_code=code)), flush=True)
    return code


if __name__ == '__main__':
    sys.exit(main())

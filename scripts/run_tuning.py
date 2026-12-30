"""Frozen single-GPU tuning queue; no test access and no automatic formal stage."""
import argparse
import csv
import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import traceback

ROOT=Path('/data1/mlhomework')
PYTHON=ROOT/'envs/mlhomework/bin/python'
DATASETS=['Grocery_and_Gourmet_Food','MovieLens_1M']
MODELS=['SASRec','GRU4Rec','SASRecCE','GRU4RecCE']


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')


def atomic_json(path,value):
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False))
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def common_config(dataset,model,lr):
    config=dict(model=model,dataset=dataset,device='cuda',purpose='tune',seed=42,
                epoch=10,early_stop=5,batch_size=64,eval_batch_size=128,history_max=50,
                emb_size=64,dropout=.2,lr=lr,threads=2,num_workers=0,l2=0.,
                topk='10,20',main_metric='NDCG@10',test_all=1,test_epoch=-1,buffer=0)
    if model in ['SASRec','SASRecCE','ReaRecERL']:
        config.update(num_layers=2,num_heads=2)
    if model in ['SASRecCE','ReaRecERL']:
        config.update(inner_size=256,input_dropout=.2,temperature=.07,reason_step=0 if model=='SASRecCE' else 2,
                      kl_weight=0. if model=='SASRecCE' else .05,hidden_act='gelu',
                      layer_norm_eps=1e-12,initializer_range=.02,reason_position=1)
    if model in ['GRU4Rec','GRU4RecCE']:
        config['hidden_size']=64
    if model=='GRU4RecCE':config['temperature']=.07
    return config


def build_plan(suite_id):
    entries=[]
    for dataset in DATASETS:
        for model in MODELS:
            for lr in [.001,.0003]:
                config=common_config(dataset,model,lr)
                run_id=f'{suite_id}_{len(entries)+1:02d}_{model}_{dataset}'
                entries.append(dict(run_id=run_id,stage='backbone',status='planned',config=config))
    for dataset in DATASETS:
        for weight in [.005,.05]:
            config=common_config(dataset,'ReaRecERL',.001)
            config['lr']=None
            config['kl_weight']=weight
            run_id=f'{suite_id}_{len(entries)+1:02d}_ReaRecERL_{dataset}'
            entries.append(dict(run_id=run_id,stage='erl',status='planned',config=config,
                                inherit_from=f'{dataset}/SASRecCE'))
    return entries


def select_best(entries,dataset,model):
    candidates=[e for e in entries if e['config']['dataset']==dataset and e['config']['model']==model]
    if len(candidates)!=2 or any(e['status']!='succeeded' for e in candidates):
        raise ValueError('Both declared candidates must finish successfully before selection')
    scores=[e['metrics']['dev']['NDCG@10'] for e in candidates]
    if not all(math.isfinite(x) for x in scores):
        raise ValueError('Invalid validation selection score')
    # Stable max selects the first declared candidate on equal validation scores.
    return max(candidates,key=lambda e:e['metrics']['dev']['NDCG@10'])


def resolve_erl(entry,entries):
    parent=select_best(entries,entry['config']['dataset'],'SASRecCE')
    config=dict(parent['config'])
    config.update(model='ReaRecERL',reason_step=2,kl_weight=entry['config']['kl_weight'])
    entry['config']=config
    entry['parent_run_id']=parent['run_id']
    return entry


def make_command(entry):
    config=entry['config']
    if config['purpose']!='tune' or config['device']!='cuda' or config['epoch']!=10:
        raise ValueError('Unexpected stage/device/budget')
    if 'evaluate_test' in config or 'max_train_samples' in config or 'max_eval_samples' in config:
        raise ValueError('Test evaluation and truncated data are forbidden')
    if any(value is None for value in config.values()):
        raise ValueError('Unresolved inherited configuration')
    return [str(PYTHON),'-I',str(ROOT/'scripts/run_experiment.py'),'--run_id',entry['run_id']]+[
        part for key,value in config.items() for part in ('--'+key,str(value))]


def verify_artifacts(entry,returncode,root=ROOT):
    directory=root/'runs'/entry['run_id']
    state=json.loads((directory/'status.json').read_text())
    if returncode or state['status']!='succeeded' or state['exit_code']!=0:
        raise RuntimeError('Child did not succeed: '+state['status'])
    metrics=json.loads((directory/'metrics.json').read_text())
    if 'test' in metrics or metrics['subset']:
        raise RuntimeError('Unexpected test access or partial data')
    for key,value in entry['config'].items():
        if state['config'].get(key)!=value:
            raise RuntimeError('Configuration mismatch: '+key)
    audit=json.loads((root/'results/data_audit.json').read_text())[entry['config']['dataset']]
    for phase in ['train','dev','test']:
        if metrics['sample_counts'][phase]!=audit['splits'][phase]['usable']:
            raise RuntimeError('Sample count mismatch')
    epochs=metrics['epochs']
    if not 1<=len(epochs)<=10 or not 1<=metrics['best_epoch']<=len(epochs):
        raise RuntimeError('Invalid epoch history')
    scores=[x['dev']['NDCG@10'] for x in epochs]
    if not all(math.isfinite(x) for x in scores):
        raise RuntimeError('Nonfinite validation metric')
    if metrics['best_epoch']!=scores.index(max(scores))+1:
        raise RuntimeError('Checkpoint selection mismatch')
    if not math.isclose(metrics['dev']['NDCG@10'],max(scores),rel_tol=1e-7,abs_tol=1e-9):
        raise RuntimeError('Reloaded checkpoint validation mismatch')
    return state,metrics


def report(directory,suite):
    rows=[]
    for entry in suite['runs']:
        cfg=entry['config']
        metric=entry.get('metrics',{})
        rows.append(dict(run_id=entry['run_id'],model=cfg['model'],dataset=cfg['dataset'],
                         stage=entry['stage'],status=entry['status'],lr=cfg['lr'],
                         kl_weight=cfg.get('kl_weight',''),best_epoch=metric.get('best_epoch',''),
                         dev_ndcg10=metric.get('dev',{}).get('NDCG@10',''),
                         epochs=len(metric.get('epochs',[])),exit_code=entry.get('exit_code','')))
    path=directory/'metrics.csv'
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    complete=sum(e['status']=='succeeded' for e in suite['runs'])
    lines=['# 有限调参进度与交接状态','',f'更新时间：{now()}',
           f'状态：**{suite["status"]}**；成功 **{complete}/20**；调度PID：{suite.get("pid","尚未启动")}',
           '', '## 已批准的边界','',
           '仅GPU7，20运行，每运行最多10轮，patience5，seed42；只用dev NDCG@10选择，禁止test评价。四个基础模型各2学习率×2数据=16；ERL继承最佳SASRecCE配置后各2个KL权重×2数据=4。',
           '不会自动启动正式三种子实验、PRL或扩大搜索；失败/显存不足/数值异常即停止后续队列。GPU7空闲不构成使用其他GPU或改变batch的授权。',
           '', '| 数据 | 模型 | lr | KL权重 | 状态 | 已跑轮数 | 最佳dev NDCG@10 |',
           '|---|---|---:|---:|---|---:|---:|']
    for row in rows:
        lines.append('| '+' | '.join(str(row[k]) for k in ['dataset','model','lr','kl_weight','status','epochs','dev_ndcg10'])+' |')
    if suite.get('error'):lines += ['', '## 阻塞', '', '```text',suite['error'],'```']
    if suite.get('selections'):
        lines += ['', '## 验证集筛选结果（不是正式测试成绩）','']
        for key,value in suite['selections'].items():lines.append(f'- {key}: `{value["run_id"]}`，dev NDCG@10={value["score"]:.6f}')
    lines += ['', '## 下一位代理须知','',
              f'- 先读取 `{directory}/status.json`、本报告及当前运行的 `runs/<run_id>/status.json`、`progress.json`；不要把旧CRS的“尚未实施”当作当前状态。',
              '- 若状态running，先用ps核对PID和命令行，不要重复启动。远端调度已脱离网页会话，网页退出不代表任务停止。',
              '- 调度使用项目级GPU7锁；每次子任务前复核代码/数据hash、磁盘，子入口复核GPU7 UUID和显存。不要编辑正在使用的训练代码，否则后续任务会因版本变化暂停。',
              '- 若状态stopped_on_failure，保留原始记录，先查失败原因。不要直接重跑整个队列；本脚本不支持自动续跑/跳过失败，修复后需明确新计划与新run_id。',
              '- 若状态succeeded，检查selections.json与全部退出码、完整样本数、checkpoint重评一致性；生成正式配置提案，确认轮数/预算后再进入三种子实验。10轮筛选不保证收敛。',
              '- 数值修复采用稳定log-softmax KL；原符号/detach/归约不变，详见docs/kl_numerical_failure_20261015.md。检查各epoch的loss_components里CE/KL，不能把负总loss自动当作效果提升。',
              '- 本目录metrics.csv只是调参登记，不能写成正式test主结果；results/metrics.csv仍为正式实验保留。',
              '- 当前基础版本、数据协议、方法审计位于docs/；本轮冻结源码与hash在本调参目录。不改其他项目，不终止陌生进程。','']
    (directory/'report.md').write_text('\n'.join(lines))
    (directory/'handoff.md').write_text('\n'.join(['# 下一位代理继续任务提示词','',
        '您正在接手ReaRec课程复现的有限调参阶段。请先核实真实状态，再继续，不重新筛论文或重建已有环境。',
        f'远端连接 ssh wCRS，唯一根目录 /data1/mlhomework；本轮目录 {directory}。',
        '用户已批准本轮20运行的有限调参，但尚未批准自动启动全部正式三种子训练。仅GPU7，无子代理授权。',
        '请按以下实时报告核验；它可能在任务运行期间更新。','']+lines))


def stop_signal(signum,frame):
    raise KeyboardInterrupt('scheduler signal '+str(signum))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--directory',required=True)
    args=parser.parse_args()
    directory=Path(args.directory).resolve()
    if directory.parent!=ROOT/'tuning':raise ValueError('Unexpected tuning directory')
    suite=json.loads((directory/'status.json').read_text())
    if suite['status']!='planned':raise ValueError('Queue cannot be started twice')
    lock=(ROOT/'tmp/tuning_gpu7.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    suite.update(status='running',pid=os.getpid(),started=now())
    child=None
    def save():
        suite['updated']=now();atomic_json(directory/'status.json',suite);report(directory,suite)
    save()
    signal.signal(signal.SIGTERM,stop_signal);signal.signal(signal.SIGINT,stop_signal)
    env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='7',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',
               TMPDIR=str(ROOT/'tmp'),TORCH_HOME=str(ROOT/'cache/torch'),CUDA_CACHE_PATH=str(ROOT/'cache/cuda'),
               TRITON_CACHE_DIR=str(ROOT/'cache/triton'),XDG_CACHE_HOME=str(ROOT/'cache/xdg'))
    code=0
    try:
        for entry in suite['runs']:
            if shutil.disk_usage(ROOT).free<5*2**30:raise RuntimeError('Insufficient project disk space')
            for rel,expected in suite['manifest'].items():
                if digest(ROOT/rel)!=expected:raise RuntimeError('Code/data changed after plan was frozen: '+rel)
            if entry['stage']=='erl':resolve_erl(entry,suite['runs'])
            command=make_command(entry)
            entry.update(status='running',started=now(),command=command)
            log=directory/(entry['run_id']+'.log')
            with log.open('x') as output:
                child=subprocess.Popen(command,cwd=ROOT/'scripts',env=env,stdin=subprocess.DEVNULL,
                                       stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
                entry.update(pid=child.pid,log=str(log));save()
                print(json.dumps(dict(event='started',run_id=entry['run_id'],pid=child.pid)),flush=True)
                returncode=child.wait()
                child=None
            entry.update(exit_code=returncode,ended=now())
            try:
                state,metrics=verify_artifacts(entry,returncode)
            except Exception:
                state_path=ROOT/'runs'/entry['run_id']/'status.json'
                state=json.loads(state_path.read_text()) if state_path.exists() else {}
                entry['status']=state.get('status','failed')
                if entry['status']=='succeeded':entry['status']='verification_failed'
                save();raise
            entry.update(status='succeeded',metrics=metrics)
            save()
            print(json.dumps(dict(event='succeeded',run_id=entry['run_id'],dev=metrics['dev'])),flush=True)
        selections={}
        for dataset in DATASETS:
            for model in MODELS+['ReaRecERL']:
                best=select_best(suite['runs'],dataset,model)
                selections[dataset+'/'+model]=dict(run_id=best['run_id'],score=best['metrics']['dev']['NDCG@10'],
                                                  best_epoch=best['metrics']['best_epoch'],config=best['config'])
        suite.update(status='succeeded',selections=selections)
        atomic_json(directory/'selections.json',selections)
    except BaseException as error:
        # Only the child this scheduler spawned may be signalled; never any other GPU process.
        if child is not None and child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            try:child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGKILL);child.wait()
        suite['status']='cancelled' if isinstance(error,KeyboardInterrupt) else 'stopped_on_failure'
        suite['error']=traceback.format_exc()
        for entry in suite['runs']:
            if entry['status']=='running':entry['status']='interrupted'
        code=130 if isinstance(error,KeyboardInterrupt) else 1
        print(suite['error'],file=sys.stderr,flush=True)
    finally:
        suite.update(exit_code=code,ended=now());save()
        print(json.dumps(dict(event='terminal',status=suite['status'],exit_code=code)),flush=True)
    return code


if __name__=='__main__':
    sys.exit(main())

"""Formal boundaries and artifact checks; synthetic artifacts only, no CUDA."""
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import pytest

REAL = Path('/data1/mlhomework')

def load(name):
    spec=importlib.util.spec_from_file_location(name, REAL/'scripts'/(name+'.py'))
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

formal=load('run_formal')
summary=load('summarize_formal')


def inputs():
    proposal=json.loads((REAL/'configs/formal_proposal_20261015.json').read_text())
    proposal.update(approved=True,authorization_quote='继续，直到输出完整实验报告')
    selections=json.loads((REAL/'tuning/tune_20261015T144827/selections.json').read_text())
    return proposal,selections


def suite():
    proposal,selections=inputs()
    return dict(suite_id='synthetic_formal',status='planned',approved_proposal=proposal,
                locked_selections=selections,manifest={},runs=formal.build_plan(proposal,selections,'synthetic_formal'))


def test_exact_formal_budget_and_single_test_flag():
    state=suite()
    formal.validate_plan(state)
    assert len(state['runs'])==len({e['run_id'] for e in state['runs']})==30
    assert {e['config']['seed'] for e in state['runs']}=={42,43,44}
    for e in state['runs']:
        command=formal.make_command(e)
        assert command.count('--evaluate_test')==1
        assert 'True' not in command
        assert e['config']['epoch']==50 and e['config']['early_stop']==10
        assert e['config']['purpose']=='formal'


@pytest.mark.parametrize('key,value',[('approved',False),('gpu',6),('runs',31),('seeds',[42]),('prl',True),('ablations',True),('automatic_retries',True)])
def test_formal_requires_exact_approval(key,value):
    p,s=inputs();p[key]=value
    with pytest.raises(ValueError):formal.build_plan(p,s,'blocked')


@pytest.mark.parametrize('key,value',[('epoch',100),('early_stop',5),('seed',45),('evaluate_test',False),('batch_size',128),('purpose','tune'),('max_train_samples',1)])
def test_reject_configuration_expansion(key,value):
    e=suite()['runs'][0];e['config'][key]=value
    with pytest.raises(ValueError):formal.make_command(e)


def test_no_reselection_or_mutated_plan():
    state=suite();state['runs'][0]['config']['lr']=.01
    with pytest.raises(ValueError,match='Locked'):formal.validate_plan(state)
    p,s=inputs();p['configurations']['MovieLens_1M/ReaRecERL']['lr']=.001
    with pytest.raises(ValueError,match='differs'):formal.build_plan(p,s,'blocked')


def artifacts(tmp_path):
    e=suite()['runs'][0]
    d=tmp_path/'runs'/e['run_id'];d.mkdir(parents=True)
    (tmp_path/'results').mkdir()
    counts=dict(train=3,dev=2,test=2)
    audit={e['config']['dataset']:dict(items=20,splits={k:dict(usable=v) for k,v in counts.items()})}
    (tmp_path/'results/data_audit.json').write_text(json.dumps(audit))
    ranks={'user_id':[1,2],'rank':[1,11]}
    scores={'NDCG@10':.5,'HR@10':.5,'NDCG@20':(.5+.5/math.log2(12)),'HR@20':1.}
    epochs=[dict(epoch=i,loss=1.,dev=scores,loss_components={}) for i in range(1,12)]
    m=dict(best_epoch=1,dev=scores,test=scores,subset=False,sample_counts=counts,checkpoint_bytes=3,epochs=epochs)
    state=dict(status='succeeded',exit_code=0,config=e['config'],sample_counts=counts,gpu='7, '+formal.GPU_UUID+', 24000, 0')
    (d/'best.pt').write_bytes(b'123')
    for name,obj in [('status.json',state),('metrics.json',m),('progress.json',dict(epoch=11,samples=3,batch=1,batches=1)),('dev_ranks.json',ranks),('test_ranks.json',ranks)]:
        (d/name).write_text(json.dumps(obj))
    (d/'epochs.jsonl').write_text('\n'.join(json.dumps(x) for x in epochs)+'\n')
    return e,d,m,state


def test_verify_all_metrics_full_data_early_stop_and_ties(tmp_path):
    e,d,m,state=artifacts(tmp_path)
    actual_state,actual=formal.verify_artifacts(e,0,root=tmp_path)
    assert actual==m and actual_state==state
    with pytest.raises(RuntimeError,match='succeed'):formal.verify_artifacts(e,1,root=tmp_path)


@pytest.mark.parametrize('mutation',['test_metric','best_epoch','subset','nan','counts','checkpoint','ranks'])
def test_reject_corrupted_artifacts(tmp_path,mutation):
    e,d,m,state=artifacts(tmp_path)
    if mutation=='test_metric':m['test']=dict(m['test'],**{'HR@10':.9})
    if mutation=='best_epoch':m['best_epoch']=2
    if mutation=='subset':m['subset']=True
    if mutation=='nan':
        m['epochs'][0]['loss']=float('nan')
        (d/'epochs.jsonl').write_text('\n'.join(json.dumps(x) for x in m['epochs'])+'\n')
    if mutation=='counts':m['sample_counts']['test']=1
    if mutation=='checkpoint':(d/'best.pt').write_bytes(b'wrong')
    if mutation=='ranks':(d/'test_ranks.json').write_text(json.dumps(dict(user_id=[1,2],rank=[0,11])))
    (d/'metrics.json').write_text(json.dumps(m))
    with pytest.raises(RuntimeError):formal.verify_artifacts(e,0,root=tmp_path)


@pytest.mark.parametrize('length',[10,12])
def test_patience_is_not_silently_changed(tmp_path,length):
    e,d,m,state=artifacts(tmp_path)
    template=m['epochs'][0]
    m['epochs']=[dict(template,epoch=i) for i in range(1,length+1)]
    (d/'metrics.json').write_text(json.dumps(m))
    (d/'epochs.jsonl').write_text('\n'.join(json.dumps(x) for x in m['epochs'])+'\n')
    with pytest.raises(RuntimeError,match='patience'):formal.verify_artifacts(e,0,root=tmp_path)


@pytest.mark.parametrize('fail_at',[None,2])
def test_scheduler_stops_on_failure_no_restarts(tmp_path,monkeypatch,fail_at):
    state=suite()
    (tmp_path/'tmp').mkdir();(tmp_path/'scripts').mkdir()
    d=tmp_path/'formal'/state['suite_id'];d.mkdir(parents=True)
    (d/'status.json').write_text(json.dumps(state))
    monkeypatch.setattr(formal,'ROOT',tmp_path)
    monkeypatch.setattr(sys,'argv',['run_formal.py','--directory',str(d)])
    monkeypatch.setattr(formal.signal,'signal',lambda *args:None)
    calls=[];finalized=[]
    class Process:
        def __init__(self,command,**kwargs):
            self.pid=900000+len(calls);calls.append(command)
        def wait(self,**kwargs):return int(bool(fail_at and len(calls)==fail_at))
    monkeypatch.setattr(formal.subprocess,'Popen',Process)
    def verify(entry,code):
        if code:raise RuntimeError('synthetic failure')
        return dict(elapsed_seconds=1),dict(epochs=[{}],best_epoch=1)
    monkeypatch.setattr(formal,'verify_artifacts',verify)
    monkeypatch.setattr(formal,'finalize',lambda *args:finalized.append(True))
    code=formal.main()
    current=json.loads((d/'status.json').read_text())
    assert len(calls)==(fail_at or 30)
    assert code==(1 if fail_at else 0)
    assert current['status']==('stopped_on_failure' if fail_at else 'succeeded')
    assert bool(finalized)==(fail_at is None)
    assert (d/'handoff.md').exists()
    with pytest.raises(ValueError,match='twice'):formal.main()


def test_summary_has_true_test_columns_and_sample_std(tmp_path):
    state=suite();directory=tmp_path/'formal/synthetic';directory.mkdir(parents=True)
    (tmp_path/'results').mkdir()
    (tmp_path/'results/metrics.csv').write_text('run_id\n')
    state['previous_metrics_sha256']=hashlib.sha256((tmp_path/'results/metrics.csv').read_bytes()).hexdigest()
    for e in state['runs']:
        score=.1+(e['config']['seed']-42)*.01
        metrics=dict(epochs=[dict(train_seconds=1,validation_seconds=.1)],best_epoch=1,parameters=3,
                     sample_counts=dict(train=3,dev=2,test=2),peak_allocated_mib=1,peak_reserved_mib=2,checkpoint_bytes=3,
                     dev={k:.3 for k in summary.METRICS},test={k:score for k in summary.METRICS})
        e.update(status='succeeded',exit_code=0,metrics=metrics,elapsed_seconds=2)
    result=summary.summarize(directory,state,root=tmp_path)
    g=result['aggregates']['MovieLens_1M/SASRec']['test']['NDCG@10']
    assert g['mean']==pytest.approx(.11) and g['sample_std']==pytest.approx(.01)
    text=(tmp_path/'results/metrics.csv').read_text()
    assert 'test_ndcg10' in text and len(text.splitlines())==31
    assert (directory/'summary.md').exists()


def test_frozen_hash_change_stops_before_any_child(tmp_path,monkeypatch):
    state=suite();state['manifest']={'scripts/frozen.py':'not-the-real-hash'}
    (tmp_path/'tmp').mkdir();(tmp_path/'scripts').mkdir()
    (tmp_path/'scripts/frozen.py').write_text('changed')
    d=tmp_path/'formal'/state['suite_id'];d.mkdir(parents=True)
    (d/'status.json').write_text(json.dumps(state))
    monkeypatch.setattr(formal,'ROOT',tmp_path)
    monkeypatch.setattr(sys,'argv',['run_formal.py','--directory',str(d)])
    monkeypatch.setattr(formal.signal,'signal',lambda *args:None)
    def never(*args,**kwargs):raise AssertionError('Must not launch a child')
    monkeypatch.setattr(formal.subprocess,'Popen',never)
    assert formal.main()==1
    result=json.loads((d/'status.json').read_text())
    assert result['status']=='stopped_on_failure' and 'Frozen code/data changed' in result['error']


def test_existing_run_directory_is_not_overwritten(tmp_path,monkeypatch):
    state=suite();(tmp_path/'tmp').mkdir()
    d=tmp_path/'formal'/state['suite_id'];d.mkdir(parents=True)
    (d/'status.json').write_text(json.dumps(state))
    (tmp_path/'runs'/state['runs'][0]['run_id']).mkdir(parents=True)
    monkeypatch.setattr(formal,'ROOT',tmp_path)
    monkeypatch.setattr(sys,'argv',['run_formal.py','--directory',str(d)])
    with pytest.raises(ValueError,match='must be new'):formal.main()
    assert json.loads((d/'status.json').read_text())['status']=='planned'


def test_project_gpu_lock_blocks_second_scheduler(tmp_path,monkeypatch):
    import fcntl
    state=suite();(tmp_path/'tmp').mkdir()
    d=tmp_path/'formal'/state['suite_id'];d.mkdir(parents=True)
    (d/'status.json').write_text(json.dumps(state))
    monkeypatch.setattr(formal,'ROOT',tmp_path)
    monkeypatch.setattr(sys,'argv',['run_formal.py','--directory',str(d)])
    with (tmp_path/'tmp/tuning_gpu7.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):formal.main()
    assert json.loads((d/'status.json').read_text())['status']=='planned'

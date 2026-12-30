import copy
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import pytest

ROOT=Path('/data1/mlhomework')
spec=importlib.util.spec_from_file_location('tuning_scheduler',ROOT/'scripts/run_tuning.py')
tuning=importlib.util.module_from_spec(spec)
spec.loader.exec_module(tuning)


def test_declared_grid_has_exact_budget():
    entries=tuning.build_plan('test_grid')
    assert len(entries)==20
    assert len({e['run_id'] for e in entries})==20
    assert sum(e['stage']=='backbone' for e in entries)==16
    assert sum(e['stage']=='erl' for e in entries)==4
    for e in entries[:16]:
        command=tuning.make_command(e)
        assert '--evaluate_test' not in command
        assert e['config']['epoch']==10 and e['config']['early_stop']==5
        assert e['config']['seed']==42 and e['config']['batch_size']==64
    with pytest.raises(ValueError,match='Unresolved'):
        tuning.make_command(entries[16])


def test_erl_inherits_matched_backbone_and_validation_selection():
    entries=tuning.build_plan('test_inherit')
    for e in entries[:16]:
        e['status']='succeeded'
        e['metrics']={'dev':{'NDCG@10':.1 if e['config']['lr']==.001 else .2}}
    target=tuning.resolve_erl(entries[16],entries)
    parent=tuning.select_best(entries,target['config']['dataset'],'SASRecCE')
    assert target['parent_run_id']==parent['run_id']
    for key,value in parent['config'].items():
        if key not in ['model','reason_step','kl_weight']:
            assert target['config'][key]==value
    assert target['config']['lr']==.0003
    assert target['config']['kl_weight']==.005 and target['config']['reason_step']==2
    assert '--evaluate_test' not in tuning.make_command(target)


def test_selection_requires_both_successes_and_stable_ties():
    entries=tuning.build_plan('test_ties')
    with pytest.raises(ValueError):tuning.select_best(entries,tuning.DATASETS[0],'SASRec')
    for e in entries[:2]:e.update(status='succeeded',metrics={'dev':{'NDCG@10':.1}})
    assert tuning.select_best(entries,tuning.DATASETS[0],'SASRec') is entries[0]
    entries[1]['metrics']['dev']['NDCG@10']=float('nan')
    with pytest.raises(ValueError):tuning.select_best(entries,tuning.DATASETS[0],'SASRec')


@pytest.mark.parametrize('key,value',[('purpose','formal'),('device','cpu'),('epoch',11),
                                    ('evaluate_test',True),('max_train_samples',1),('max_eval_samples',1)])
def test_queue_forbids_scope_expansion(key,value):
    entry=tuning.build_plan('test_scope')[0]
    entry['config'][key]=value
    with pytest.raises(ValueError):tuning.make_command(entry)


@pytest.mark.parametrize('fail_at',[None,3])
def test_scheduler_runs_in_order_or_stops_without_more_children(tmp_path,monkeypatch,fail_at):
    (tmp_path/'tmp').mkdir();(tmp_path/'scripts').mkdir()
    directory=tmp_path/'tuning'/'synthetic'
    directory.mkdir(parents=True)
    entries=tuning.build_plan('synthetic')
    (directory/'status.json').write_text(json.dumps(dict(status='planned',manifest={},runs=entries)))
    monkeypatch.setattr(tuning,'ROOT',tmp_path)
    monkeypatch.setattr(sys,'argv',['run_tuning.py','--directory',str(directory)])
    monkeypatch.setattr(tuning.signal,'signal',lambda *args:None)
    calls=[]
    class Process:
        def __init__(self,command,**kwargs):
            self.pid=900000+len(calls)
            calls.append(command)
        def wait(self,**kwargs):return 1 if fail_at and len(calls)==fail_at else 0
    monkeypatch.setattr(tuning.subprocess,'Popen',Process)
    def verify(entry,returncode):
        if returncode:raise RuntimeError('synthetic failure')
        return {},dict(dev={'NDCG@10':.1 if entry['config']['lr']==.001 else .2},best_epoch=1,epochs=[{}])
    monkeypatch.setattr(tuning,'verify_artifacts',verify)
    code=tuning.main()
    state=json.loads((directory/'status.json').read_text())
    assert (directory/'report.md').exists() and (directory/'handoff.md').exists()
    if fail_at:
        assert code==1 and len(calls)==fail_at
        assert state['status']=='stopped_on_failure'
        assert sum(e['status']=='planned' for e in state['runs'])==20-fail_at
        assert not (directory/'selections.json').exists()
    else:
        assert code==0 and len(calls)==20 and state['status']=='succeeded'
        assert len(state['selections'])==10
        assert all(e['config']['lr']==.0003 for e in state['runs'][16:])
    with pytest.raises(ValueError,match='twice'):tuning.main()

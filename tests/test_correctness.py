import argparse
import copy
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace, ModuleType
import sys
import numpy as np
import pandas as pd
import pytest
import torch
from torch.nn import functional as F

ROOT=Path('/data1/mlhomework')
sys.path.insert(0,str(ROOT/'code/ReChorus/src'))
from helpers.FairSeqReader import FairSeqReader, FairDataset
from helpers.FairRunner import FairRunner, filtered_ranks, rank_metrics
from helpers.BaseRunner import BaseRunner
from models.sequential.ReaRecERL import ReaRecERL, pairwise_kl
from models.sequential.SASRecCE import SASRecCE
from models.sequential.FairBaselines import SASRecFair, GRU4RecFair, GRU4RecCE

MODELS=[SASRecFair,GRU4RecFair,SASRecCE,GRU4RecCE,ReaRecERL]
torch.set_num_threads(2)


def args_for(cls, **kwargs):
    parser=argparse.ArgumentParser()
    cls.parse_model_args(parser)
    args=parser.parse_args([])
    defaults=dict(device=torch.device('cpu'), model_path='/unused.pt', buffer=0,
                  emb_size=16, num_layers=2, num_heads=2, inner_size=32,
                  history_max=8, dropout=0., input_dropout=0., hidden_size=16,
                  reason_step=2, temperature=.2, kl_weight=.05)
    for key,value in dict(defaults,**kwargs).items():
        setattr(args,key,value)
    return args


def model_for(cls, **kwargs):
    torch.manual_seed(42)
    return cls(args_for(cls,**kwargs),SimpleNamespace(n_users=5,n_items=12))


def feed():
    return dict(item_id=torch.tensor([[4,7,9],[5,8,10],[6,9,11]]),
                target_id=torch.tensor([4,5,6]), user_id=torch.tensor([1,2,3]),
                history_items=torch.tensor([[1,2,3],[2,3,0],[3,0,0]]),
                history_times=torch.tensor([[1,2,3],[1,2,0],[1,0,0]]),
                lengths=torch.tensor([3,2,1]),position=torch.tensor([3,2,1]),
                batch_size=3,phase='train')


@pytest.mark.parametrize('cls',MODELS)
def test_shapes_loss_gradients_and_legal_catalog(cls):
    model=model_for(cls)
    output=model(feed())
    assert output['prediction'].shape==(3,3)
    scores=model.full_scores(feed())
    assert scores.shape==(3,11)
    loss=model.loss(output)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    if cls in [SASRecCE,ReaRecERL]:
        assert torch.equal(model.item_emb.weight.grad[0],torch.zeros(16))


@pytest.mark.parametrize('cls',MODELS)
def test_padding_invariance(cls):
    model=model_for(cls).eval()
    batch=feed()
    padded=dict(batch,history_items=F.pad(batch['history_items'],(0,3)))
    with torch.no_grad():
        torch.testing.assert_close(model(batch)['prediction'],model(padded)['prediction'],atol=2e-6,rtol=1e-5)


@pytest.mark.parametrize('cls',MODELS)
def test_candidate_scores_and_label_shuffle(cls):
    model=model_for(cls).eval()
    batch=feed()
    with torch.no_grad():
        scores=model.full_scores(batch)
        torch.testing.assert_close(scores.gather(1,batch['item_id']-1),model(batch)['prediction'],atol=1e-6,rtol=1e-5)
        permuted=dict(batch,item_id=batch['item_id'].flip(1))
        torch.testing.assert_close(model(permuted)['prediction'],model(batch)['prediction'].flip(1))
        if getattr(model,'uses_ce',False):
            torch.testing.assert_close(model.loss(model(permuted)),model.loss(model(batch)))


def test_zero_reasoning_is_exact_matched_backbone():
    base=model_for(SASRecCE)
    erl=model_for(ReaRecERL,reason_step=0)
    erl.load_state_dict(base.state_dict(),strict=True)
    torch.testing.assert_close(base(feed())['logits'],erl(feed())['logits'],atol=0,rtol=0)
    torch.testing.assert_close(base.loss(base(feed())),erl.loss(erl(feed())),atol=0,rtol=0)
    assert erl(feed())['states'].shape==(3,1,16)


def test_pairwise_kl_value_gradient_direction_and_detach():
    torch.manual_seed(13)
    logits=torch.randn(2,3,11,dtype=torch.float64,requires_grad=True)
    p=logits.softmax(-1)
    reference=F.kl_div(logits.detach().log_softmax(-1).unsqueeze(2),p.unsqueeze(1),reduction='none').sum(-1)
    mask=~torch.eye(3,dtype=torch.bool)
    expected=reference[:,mask].mean()
    actual=pairwise_kl(logits)
    torch.testing.assert_close(actual,expected,atol=1e-12,rtol=1e-12)
    grad_expected=torch.autograd.grad(expected,logits,retain_graph=True)[0]
    grad_actual=torch.autograd.grad(actual,logits)[0]
    torch.testing.assert_close(grad_actual,grad_expected,atol=1e-12,rtol=1e-12)
    one=torch.randn(2,1,11,requires_grad=True)
    assert pairwise_kl(one).item()==0
    assert torch.isfinite(torch.autograd.grad(pairwise_kl(one),one)[0]).all()


def test_auxiliary_zero_and_negative_kl_sign():
    model=model_for(ReaRecERL)
    output=model(feed())
    ce=F.cross_entropy(output['logits'],feed()['target_id']-1)
    kl=pairwise_kl(output['states']@model.item_emb.weight[1:].T/model.temperature)
    torch.testing.assert_close(model.loss(output),ce-model.kl_weight*kl)
    model.kl_weight=0
    torch.testing.assert_close(model.loss(output),ce,atol=0,rtol=0)


@pytest.mark.parametrize('cls',MODELS)
def test_save_load_eval_determinism(cls):
    model=model_for(cls,dropout=.3,input_dropout=.2).eval()
    storage=io.BytesIO()
    torch.save(model.state_dict(),storage)
    storage.seek(0)
    restored=model_for(cls,dropout=.3,input_dropout=.2).eval()
    restored.load_state_dict(torch.load(storage,weights_only=True))
    with torch.inference_mode():
        a,b,c=model(feed())['prediction'],model(feed())['prediction'],restored(feed())['prediction']
    torch.testing.assert_close(a,b,atol=0,rtol=0)
    torch.testing.assert_close(a,c,atol=0,rtol=0)
    assert not a.requires_grad
    assert all(p.grad is None for p in model.parameters())


def test_causal_attention_cannot_read_future_history():
    model=model_for(SASRecCE).eval()
    batch=feed()
    outputs=[]
    handle=model.trm_encoder.layer[-1].register_forward_hook(lambda m,a,o:outputs.append(o[0].detach().clone()))
    model(batch)
    modified=copy.deepcopy(batch)
    modified['history_items'][0,2]=10
    model(modified)
    handle.remove()
    torch.testing.assert_close(outputs[0][0,:2],outputs[1][0,:2],atol=0,rtol=0)
    changed=copy.deepcopy(batch)
    changed['target_id']=torch.tensor([9,10,11])
    torch.testing.assert_close(model.encode_states(batch),model.encode_states(changed),atol=0,rtol=0)


def test_author_wrapper_equivalence():
    source=(ROOT/'upstream/ReaRec/src/utils/layers.py').read_text()
    source=source.replace('from utils.constants import *','MAX_ITEM_SEQ_LEN = 50')
    author=ModuleType('reviewed_author_layers')
    exec(compile(source,'reviewed_author_layers','exec'),author.__dict__)
    model=model_for(ReaRecERL).eval()
    transformer=author.TransformerEncoder(n_layers=2,n_heads=2,hidden_size=16,inner_size=32,
        hidden_dropout_prob=0,attn_dropout_prob=0,hidden_act='gelu',layer_norm_eps=1e-12)
    wrapper=author.ReaRecAutoRegressiveWrapper(transformer,16,2).eval()
    transformer.load_state_dict(model.trm_encoder.state_dict())
    wrapper.LayerNorm.load_state_dict(model.input_norm.state_dict())
    wrapper.reason_pos_emb.load_state_dict(model.reason_pos_emb.state_dict())
    batch=feed()
    emb=torch.zeros(3,50,16)
    for row,length in enumerate(batch['lengths'].tolist()):
        emb[row,-length:]=model.item_emb(batch['history_items'][row,:length])+model.pos_emb(torch.arange(length))
    with torch.no_grad():
        expected=wrapper(emb,batch['lengths'])
        actual=model.encode_states(batch)
    torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-5)


def test_metric_hand_calculation_and_framework_agreement():
    predictions=np.array([[3.,2.,1.],[2.,3.,1.],[1.,2.,3.]])
    ours=rank_metrics([1,2,3],(1,2,10,20))
    upstream=BaseRunner.evaluate_method(predictions,[1,2,10,20],['NDCG','HR'])
    assert ours==upstream
    assert ours['HR@1']==pytest.approx(1/3)
    assert ours['NDCG@2']==pytest.approx((1+1/np.log2(3))/3)


def test_filtering_repeat_target_future_and_ties():
    scores=torch.tensor([[99.,4.,3.,5.],[2.,2.,1.,0.]])
    targets=torch.tensor([2,1])
    # A historical repeat target must remain recommendable; unobserved item4 remains a competitor.
    ranks=filtered_ranks(scores,targets,[[1,2],[]])
    assert ranks.tolist()==[2,2]
    assert scores[0,0]==99 # input not mutated


def write_toy(tmp_path,duplicate=False,leak=False):
    root=tmp_path/'toy'
    root.mkdir()
    train=[[1,1,1],[1,2,2],[2,2,1],[2,3,2]]
    if duplicate: train.append([1,2,2])
    frames=dict(train=train,dev=[[1,3,0 if leak else 3],[2,1,3]],test=[[1,2,4],[2,4,4]])
    for phase,rows in frames.items():
        pd.DataFrame(rows,columns=['user_id','item_id','time']).to_csv(root/(phase+'.csv'),sep='\t',index=False)
    return SimpleNamespace(path=str(tmp_path),dataset='toy',sep='\t')


def test_reader_duplicate_identity_history_boundaries(tmp_path):
    corpus=FairSeqReader(write_toy(tmp_path,duplicate=True))
    assert len(corpus.data_df['train'])==5
    assert corpus.data_df['train'].position.tolist()==[0,1,0,1,2]
    assert corpus.user_his[1][:int(corpus.data_df['dev'].iloc[0].position)]==[(1,1),(2,2),(2,2)]
    model=ReaRecERL(args_for(ReaRecERL),corpus)
    dataset=FairDataset(model,corpus,'train')
    assert len(dataset)==3
    assert dataset[0]['history_items'].tolist()==[1]
    dev=FairDataset(model,corpus,'dev')
    assert dev[0]['item_id'].tolist()==[3]
    assert dev[0]['target_id']==3
    test=FairDataset(model,corpus,'test')
    assert test[0]['history_items'].tolist()==[1,2,2,3]


def test_reader_rejects_cross_split_future_leakage(tmp_path):
    with pytest.raises(ValueError,match='held-out'):
        FairSeqReader(write_toy(tmp_path,leak=True))


@pytest.mark.parametrize('cls',MODELS)
def test_tiny_batch_overfits(cls):
    model=model_for(cls,kl_weight=0)
    batch=feed()
    optimizer=torch.optim.Adam(model.parameters(),lr=.01)
    start=float(model.loss(model(batch)).detach())
    for _ in range(100):
        optimizer.zero_grad()
        loss=model.loss(model(batch))
        loss.backward()
        optimizer.step()
    final=float(model.loss(model(batch)).detach())
    assert final<start*.15,(cls.__name__,start,final)
    with torch.no_grad():
        prediction=model(batch)['prediction']
        assert (prediction.argmax(-1)==0).all()


@pytest.mark.parametrize('memory',['3612','3612 MiB','1799 MiB'])
def test_gpu_resource_parser_with_and_without_units(memory):
    spec=importlib.util.spec_from_file_location('project_entry',ROOT/'scripts/run_experiment.py')
    entry=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    snapshot='7, GPU-69cf55d7-a502-584f-4500-24afefc33238, '+memory+', 99 %'
    assert entry.gpu_free_mib(snapshot)==int(memory.split()[0])
    with pytest.raises(RuntimeError):
        entry.gpu_free_mib(snapshot.replace('7, GPU','6, GPU'))
    with pytest.raises(RuntimeError):
        entry.gpu_free_mib(snapshot.replace('GPU-69cf55d7','GPU-different'))

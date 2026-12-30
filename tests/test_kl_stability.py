"""KL stability regression: preserve detached-reference direction and reduction."""
import sys
from pathlib import Path
import pytest
import torch
from torch.nn import functional as F

ROOT=Path('/data1/mlhomework')
sys.path.insert(0,str(ROOT/'code/ReChorus/src'))
from models.sequential.ReaRecERL import pairwise_kl


def stable_reference(logits):
    logp=logits.log_softmax(-1)
    terms=[]
    for i in range(logits.shape[1]):
        for j in range(logits.shape[1]):
            if i!=j:
                terms.append((logp[:,j].exp()*(logp[:,j]-logp[:,i].detach())).sum(-1))
    return torch.stack(terms).mean()


@pytest.mark.parametrize('scale',[1.,20.,100.,200.])
def test_extreme_logits_keep_finite_correct_value_and_gradient(scale):
    torch.manual_seed(7)
    x=(torch.randn(2,3,17)*scale).requires_grad_()
    value=pairwise_kl(x)
    gradient=torch.autograd.grad(value,x)[0]
    double=x.detach().double().requires_grad_()
    expected=stable_reference(double)
    expected_gradient=torch.autograd.grad(expected,double)[0]
    assert torch.isfinite(value)
    assert torch.isfinite(gradient).all()
    torch.testing.assert_close(value.double(),expected,atol=2e-4,rtol=2e-5)
    torch.testing.assert_close(gradient.double(),expected_gradient,atol=2e-4,rtol=2e-4)


def test_old_probability_target_kl_has_nan_at_underflow():
    x=torch.tensor([[[0.,-150.,-200.],[-150.,0.,-200.]]],requires_grad=True)
    old=F.kl_div(x.detach().log_softmax(-1)[:,0],x.softmax(-1)[:,1],reduction='sum')
    assert torch.isfinite(old)
    assert not torch.isfinite(torch.autograd.grad(old,x)[0]).all()
    new_x=x.detach().clone().requires_grad_()
    value=pairwise_kl(new_x)
    assert value.item()==150.
    assert torch.isfinite(torch.autograd.grad(value,new_x)[0]).all()

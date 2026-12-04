import pytest
import torch
from src.fdi_condition import FDICondition, FDIBlockModulation


def test_all_32_fdi_and_exact_condition_gradients():
    jaw=torch.arange(2).repeat_interleave(16)
    pos=torch.arange(1,17).repeat(2)
    expected=torch.tensor([10*q+i for q in range(1,5) for i in range(1,9)])
    assert torch.equal(FDICondition.get_fdi(jaw,pos),expected)
    layer=FDICondition(64)
    token,mask=layer(jaw,pos)
    assert token.shape==(32,64) and mask.all()
    assert torch.unique(token.detach(),dim=0).shape[0]==32
    bridge=FDIBlockModulation(32,64)
    out=bridge(torch.randn(32,5,32),token,mask)
    out.square().mean().backward()
    for embedding in (layer.exact,layer.arch,layer.quadrant,layer.ordinal,layer.kind):
        assert embedding.weight.grad is not None
        assert torch.isfinite(embedding.weight.grad).all()
        assert embedding.weight.grad.abs().sum()>0


def test_dedicated_scope_and_exact_bypass():
    layer=FDICondition(64,dedicated_fdis=(16,26,36,46))
    token,mask=layer(torch.tensor([0,0,1,1]),torch.tensor([6,14,6,14]))
    assert not mask.any() and torch.count_nonzero(token)==0
    bridge=FDIBlockModulation(32,64)
    with torch.no_grad():bridge.project.bias.fill_(1)
    x=torch.randn(4,5,32)
    assert torch.equal(bridge(x,token,mask),x)
    with pytest.raises(ValueError,match="outside dedicated"):
        layer(torch.tensor([0]),torch.tensor([5]))
    one=FDICondition(64,dedicated_fdis=(16,))
    with pytest.raises(ValueError,match="outside dedicated"):
        one(torch.tensor([1]),torch.tensor([6]))
    with pytest.raises(ValueError):
        FDICondition(64,dedicated_fdis=(19,))


def test_mcdg_dedicated_mask_and_geometry_unchanged():
    from src.model import MCDGConditionEncoder
    layer=MCDGConditionEncoder(image_dim=8,hidden_dim=32,point_dim=8,num_heads=4,
                               margin_points=8,view_tokens=2,jaw_tokens=4,
                               target_condition=FDICondition(32,dedicated_fdis=(16,26))).eval()
    batch=dict(view_features=torch.zeros(1,3,2,8),
               view_mask=torch.zeros(1,3,dtype=torch.bool),
               jaw=torch.tensor([0]),target_position=torch.tensor([6]),
               margin_line=torch.randn(1,8,3))
    with torch.no_grad():
        a=layer(**batch)
        b=layer(**{**batch,"target_position":torch.tensor([14])})
    assert not a["fdi_enabled"].any() and not a["mask"][:,6].any()
    assert a["mask"][:,7:16].all()
    torch.testing.assert_close(a["global_condition"],b["global_condition"])
    torch.testing.assert_close(a["predicted_size"],b["predicted_size"])
    torch.testing.assert_close(a["tokens"],b["tokens"])

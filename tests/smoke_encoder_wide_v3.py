"""Real CUDA smoke of the widened encoder-only condition path."""
import torch
from src.encoder_wide_fdg_v3 import build_encoder_wide_v3
from tests.run_wide_fdg_500 import WideFDGModel


def main():
    assert torch.cuda.device_count()==1 and "L40S" in torch.cuda.get_device_name(0)
    torch.manual_seed(1024)
    model=build_encoder_wide_v3(WideFDGModel,image_dim=768).cuda().train()
    assert model.config.hidden_dim==512 and model.config.base_channels==64
    assert model.config.resolution==128 and model.config.coarse_resolution==32
    assert model.local_head[0].in_features==585
    enc=model.condition_encoder
    assert not hasattr(enc.point_encoder,"dec") and enc.jaw_queries.shape==(1,64,512)
    d="cuda";n=4096
    xyz=torch.randn(1,n,3,device=d)*3
    normal=torch.nn.functional.normalize(torch.randn_like(xyz),dim=-1)
    t=torch.arange(128,device=d)*torch.pi/64
    margin=torch.stack((4*t.cos(),3*t.sin(),torch.zeros_like(t)),dim=-1)[None]
    batch=dict(view_features=torch.zeros(1,3,4,768,device=d),
               view_mask=torch.zeros(1,3,dtype=torch.bool,device=d),
               jaw=torch.zeros(1,dtype=torch.long,device=d),
               target_position=torch.full((1,),6,dtype=torch.long,device=d),
               margin_line=margin, jaw_points=torch.cat((xyz,normal),dim=-1),
               jaw_labels=torch.randint(1,17,(1,n),device=d),
               jaw_present=torch.ones(1,dtype=torch.bool,device=d),
               size_known=torch.zeros(1,dtype=torch.bool,device=d))
    torch.cuda.reset_peak_memory_stats()
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4)
    cache=model.encode(batch)
    assert cache["global"].shape==(1,512)
    assert cache["volume"].shape==(1,64,32,32,32)
    coords=torch.randint(0,128,(1,8192,3),device=d)
    out=model.predict_at_coords(cache,coords)
    assert out["fine_logits"].shape==(1,8192)
    assert out["dual_offsets"].shape==(1,8192,3)
    assert out["intersected_logits"].shape==(1,8192,3)
    loss=cache["coarse_logits"].square().mean()+sum(x.square().mean() for x in out.values())
    assert torch.isfinite(loss)
    loss.backward()
    grad=enc.point_encoder.fusion[0].weight.grad
    assert grad is not None and torch.isfinite(grad).all()
    for part in grad.split((64,128,256),dim=1):
        assert part.abs().sum()>0,"a scale received no gradient"
    assert enc.jaw_queries.grad is not None and enc.jaw_queries.grad.abs().sum()>0
    for bridge in (model.backbone.bottleneck_cross, model.backbone.decoder_cross8,
                   model.backbone.decoder_cross16):
        for weight in (bridge.attention.q_proj_weight, bridge.attention.k_proj_weight,
                       bridge.attention.v_proj_weight):
            assert weight.grad is not None and torch.isfinite(weight.grad).all()
            assert weight.grad.abs().sum()>0
    for up in model.backbone.up:
        g=up.fuse.weight.grad
        assert g is not None and torch.isfinite(g).all()
        assert all(part.abs().sum()>0 for part in g.chunk(2,dim=1))
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    model.eval()
    with torch.no_grad():
        spatial=torch.randn(1,64,32,32,32,device=d)
        conditions=enc(**batch)
        tokens=conditions["tokens"]
        mask=conditions["mask"]
        altered=tokens.clone()
        altered[~mask]=1000
        reference=model.backbone(spatial,conditions)
        masked=model.backbone(spatial,{**conditions,"tokens":altered})
        torch.testing.assert_close(reference,masked,rtol=1e-4,atol=1e-5)
        altered=tokens.clone()
        altered[mask]+=torch.randn_like(altered[mask])
        changed=model.backbone(spatial,{**conditions,"tokens":altered})
        assert (reference-changed).abs().mean()>1e-5
    print("ENCODER_V3_CUDA_SMOKE_OK", "parameters",sum(p.numel() for p in model.parameters()),
          "loss",float(loss.detach()),"grad_norm",float(norm),
          "peak_mib",torch.cuda.max_memory_allocated()/2**20,flush=True)

if __name__=="__main__":
    main()

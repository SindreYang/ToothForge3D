"""Geometry-only supervision through the official frozen shape decoder.
Training uses GT sparse support and subdivision routing, never GT feature values
as decoder inputs. Free-running inference does not use either GT cache.
"""
import torch
from torch.nn import functional as F


def prepare_geometry(fdg, support):
    from trellis2.modules.sparse import SparseTensor, SparseSpatial2Channel
    xyz=torch.as_tensor(fdg["coords"],device="cuda",dtype=torch.int32)
    coords=torch.cat((torch.zeros_like(xyz[:,:1]),xyz),1)
    offsets=torch.as_tensor(fdg["dual_offsets"],device="cuda",dtype=torch.float32)
    flags=torch.as_tensor(fdg["intersected"],device="cuda",dtype=torch.float32)
    with torch.no_grad():
        h=SparseTensor(torch.zeros((len(coords),1),device="cuda"),coords)
        guides=[]
        down=SparseSpatial2Channel(2).train()
        for i in range(4):
            h=down(h)
            guides.append(h.get_spatial_cache("subdivision").clone())
            h=h.replace(torch.zeros((len(h.coords),1),device="cuda"))
        index=(h.coords[:,1].long()*16+h.coords[:,2])*16+h.coords[:,3]
        assert len(index)==int(support.sum()) and support[0,index].all()
    return h,index,offsets,flags,coords,list(reversed(guides))


def geometry_loss(decoder,pred,mean,std,geometry):
    from trellis2.models.sc_vaes.sparse_unet_vae import SparseUnetVaeDecoder
    h,index,offsets,flags,coords,guides=geometry
    # Inherit only coordinate-derived routing cache. The decoder sees predicted
    # features, not the output of the reference VAE encoder.
    z=h.replace(pred[0,index].float()*std+mean)
    with torch.autocast(device_type="cuda",enabled=False):
        decoded,subdivisions=SparseUnetVaeDecoder.forward(decoder,z,return_subs=True)
        assert torch.equal(decoded.coords,coords),"decoder geometry alignment mismatch"
        feats=decoded.feats.float()
        vertices=(1+2*decoder.voxel_margin)*feats[:,:3].sigmoid()-decoder.voxel_margin
        offset=F.smooth_l1_loss(vertices,offsets,beta=.1)
        flag=F.binary_cross_entropy_with_logits(feats[:,3:6],flags)
        assert len(guides)==len(subdivisions)==4
        sub=sum(F.binary_cross_entropy_with_logits(s.feats.float(),g.float())
                for s,g in zip(subdivisions,guides))/4
        # Both coordinate-aligned surface offsets and intersection/subdivision
        # connectivity are differentiable, unlike hard mesh topology selection.
        loss=offset+flag+sub
    return loss,{"geometry_offset":offset,"geometry_intersection":flag,"geometry_subdivision":sub}


def patch_frozen_flex_gemm():
    """Process-local compatibility fix for the pinned FlexGEMM backward.
    Never mutate the shared environment or unfreeze official model weights.
    """
    import inspect
    import textwrap
    import importlib
    module=importlib.import_module("flex_gemm.ops.spconv.submanifold_conv3d")
    cls=module.SubMConv3dFunction
    source=textwrap.dedent(inspect.getsource(cls._sparse_submanifold_conv_backward))
    old="grad_weight = grad_weight.reshape(Co, Kw, Kh, Kd, Ci)"
    if source.count(old)!=4:
        raise RuntimeError("unexpected FlexGEMM backward implementation; inspect before patching")
    source=source.replace(old,"grad_weight = grad_weight.reshape(Co, Kw, Kh, Kd, Ci) if grad_weight is not None else None")
    scope={}
    exec(compile(source,"<v4_frozen_flex_gemm_backward>","exec"),vars(module),scope)
    cls._sparse_submanifold_conv_backward=scope["_sparse_submanifold_conv_backward"]
    # Optional bias can also be absent, but upstream backward dereferences it.
    source=textwrap.dedent(inspect.getsource(cls.backward))
    old="if not bias.requires_grad:"
    if source.count(old)!=1:
        raise RuntimeError("unexpected FlexGEMM bias backward implementation")
    source=source.replace(old,"if bias is None or not bias.requires_grad:")
    scope={}
    exec(compile(source,"<v4_frozen_flex_gemm_bias>","exec"),vars(module),scope)
    cls.backward=scope["backward"]
    # Actual CUDA numerical check: input gradient with frozen weights must
    # match the same operation with trainable weights. Keep default algorithm.
    coords=torch.tensor([[0,1,1,1],[0,1,1,2],[0,1,2,1],[0,2,1,1]],device="cuda",dtype=torch.int32)
    shape=torch.Size([1,32,4,4,4])
    rng=torch.Generator(device="cuda").manual_seed(410)
    x=torch.randn(4,32,device="cuda",dtype=torch.float16,generator=rng)
    w=torch.randn(32,3,3,3,32,device="cuda",dtype=torch.float16,generator=rng)*.02
    b=torch.zeros(32,device="cuda",dtype=torch.float16)
    results=[]
    for frozen in (False,True):
        a=x.detach().clone().requires_grad_(True)
        weight=w.detach().clone().requires_grad_(not frozen)
        bias=b.detach().clone().requires_grad_(not frozen)
        y,_=module.sparse_submanifold_conv3d(a,coords,shape,weight,bias)
        g=torch.autograd.grad(y.float().square().mean(),a)[0]
        assert torch.isfinite(g).all() and g.abs().sum()>0
        results.append((y.detach(),g.detach()))
    torch.testing.assert_close(results[0][0],results[1][0],rtol=.005,atol=.0005)
    torch.testing.assert_close(results[0][1],results[1][1],rtol=.005,atol=.0005)
    print("V4_FROZEN_FLEX_GEMM_GRADIENT_OK",flush=True)

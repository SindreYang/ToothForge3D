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

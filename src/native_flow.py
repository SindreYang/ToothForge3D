"""微软 TRELLIS.2 原生 Flow 模型：仅缩小宽度与深度，从零训练。

上游源码基准：75fbf0183001ed9876c8dbb35de6b68552ee08bd。
本模块只负责模型构建，不表示训练器、数据和自由推理已完成接入。
禁止加载微软 1.3B 权重、冻结参数或替换原生注意力模块。
"""
from typing import Literal


def get_native_flow_config(stage: Literal["structure", "shape"], *, compact: bool = False) -> dict:
    """256³ 牙冠基线：结构 Flow 的噪声网格及形状 latent 均为 16³。"""
    if stage not in ("structure", "shape"):
        raise ValueError(f"Unknown native flow stage: {stage}")
    if compact and stage != "structure":
        raise ValueError("Compact profile is only for Structure Flow")
    channels = 8 if stage == "structure" else 32
    return {
        "resolution": 16,
        "in_channels": channels,
        "out_channels": channels,
        "model_channels": 256 if compact else 512,
        "cond_channels": 1024,
        "num_blocks": 6 if compact else 12,
        "num_heads": 4 if compact else 8,
        "mlp_ratio": 5.3334,
        "pe_mode": "rope",
        "share_mod": True,
        "initialization": "scaled",
        "qk_rms_norm": True,
        "qk_rms_norm_cross": True,
        "use_checkpoint": True,
    }


def build_native_flow(stage: Literal["structure", "shape"], *, compact: bool = False):
    """直接实例化官方类；不下载、不加载任何 Flow 权重。"""
    from trellis2.models import SparseStructureFlowModel, ElasticSLatFlowModel

    args = get_native_flow_config(stage, compact=compact)
    cls = SparseStructureFlowModel if stage == "structure" else ElasticSLatFlowModel
    model = cls(**args)
    model.train()
    if not all(p.requires_grad for p in model.parameters()):
        raise RuntimeError("Native flow contains frozen parameters")
    return model

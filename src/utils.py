"""牙冠开放曲面 FDG 工具：复用 TRELLIS.2 的 O-Voxel，不复制 FDG 算法。

仅保留 FDG v2：直接从原始开放冠构造稀疏标签，
在预测 Mesh 上计算柔性颈缘线距离并有限修整边界。
统一使用局部毫米坐标；FDG 内部使用归一化 [-0.5, 0.5] 坐标。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import logging

import numpy as np
import torch
from torch import Tensor

DEBUG = False
log = logging.getLogger("ToothForge3D.FDG")


def _validate_training_frame(frame_source: str) -> None:
    if frame_source not in ("provided", "scan_arch_curve", "scan_fdi_anchors"):
        raise ValueError("训练坐标系必须来自扫描，不允许设计冠插入轴或未解析方向")


@dataclass(frozen=True)
class FDGConfig:
    """原生 O-Voxel FDG 转换和颈缘线柔性修正参数。

    Attributes:
        resolution: FDG 网格分辨率。
        padding_ratio: 使用颈缘线和目标尺寸确定的空间留白比例。
        face_weight: 官方 QEF 网格转换的面片权重。
        boundary_weight: 官方 QEF 开放边界权重。
        regularization_weight: 官方 QEF 位置正则化权重。
        margin_tolerance_mm: 允许的边界贴合偏移。
        margin_samples_per_segment: 边界软贴合曲线加密数量。
        max_refine_distance_mm: 后处理允许参与微调的最大距离。
        max_refine_step_mm: 每次边界微调的最大毫米位移。
        refine_strength: 后处理的移动强度系数。
    """

    resolution: int = 128
    padding_ratio: float = 0.08
    face_weight: float = 1.0
    boundary_weight: float = 0.2
    regularization_weight: float = 0.01
    margin_tolerance_mm: float = 0.15
    margin_samples_per_segment: int = 4
    max_refine_distance_mm: float = 1.0
    max_refine_step_mm: float = 0.20
    refine_strength: float = 0.40

    def __post_init__(self):
        if self.resolution < 16:
            raise ValueError("FDG resolution 必须 >=16")
        if not 0 < self.padding_ratio < 0.4:
            raise ValueError("padding_ratio 必须在 (0,0.4)")
        if min(self.face_weight, self.boundary_weight,
               self.regularization_weight, self.margin_tolerance_mm,
               self.max_refine_distance_mm, self.max_refine_step_mm) < 0:
            raise ValueError("FDG 权重和距离不能为负")
        if self.margin_samples_per_segment < 1:
            raise ValueError("margin_samples_per_segment 必须 >=1")
        if not 0 <= self.refine_strength <= 1:
            raise ValueError("refine_strength 须在 [0,1]")


class CrownFDG:
    """只包装官方 FDG 转换接口，颈缘线保留为独立的开放边界条件。

    训练时网络预测与 coords 一一对应的 dual_offsets 和
    intersected_logits；仅支持新版 FDG v2 数据。
    """

    AABB = [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]]

    def __init__(self, config: FDGConfig | None = None):
        self.config = config or FDGConfig()

    @staticmethod
    def get_boundary_edges(
        faces: Tensor, num_vertices: int, *, allow_nonmanifold: bool = False,
    ) -> Tensor:
        """提取只属于一个面的边；默认严格拒绝非流形。

        allow_nonmanifold 仅供真实 FDG 监督拓扑的颈缘候选筛选，
        不代表可交付网格，也不能用来跳过推理质量门禁。
        """
        if faces.ndim != 2 or faces.shape[1] != 3 or faces.numel() == 0:
            raise ValueError("faces 必须是非空 [F,3]")
        if num_vertices < 3 or (faces < 0).any() or (faces >= num_vertices).any():
            raise ValueError("faces 中存在非法顶点索引")
        faces = faces.long()
        edges = torch.sort(torch.cat(
            [faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]],
            dim=0,
        ), dim=-1).values
        unique, counts = torch.unique(edges, dim=0, return_counts=True)
        if not allow_nonmanifold and (counts > 2).any():
            raise ValueError("Mesh 含非流形边，不能可靠识别颈缘线")
        return unique[counts == 1]

    @staticmethod
    def get_boundary_indices(faces: Tensor, num_vertices: int) -> Tensor:
        """边界顶点索引，可用于推理后微调（不用于计算离散点到点的训练 Loss）。"""
        return torch.unique(CrownFDG.get_boundary_edges(faces, num_vertices).reshape(-1))

    def get_condition_frame(
        self, margin_line: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """仅根据颈缘线创建独立于目标尺寸的 FDG v2 空间。

        Args:
            margin_line: 局部毫米单位颈缘线 [M,3]。
    
        Returns:
            (颈缘线中心, FDG 空间边长 mm)。
        """
        line = np.asarray(margin_line, dtype=np.float32)
        if (line.ndim != 2 or line.shape[-1] != 3 or len(line) < 3
                or not np.isfinite(line).all()):
            raise ValueError("FDG 坐标框需要有效的 margin_line [M,3]")
        center = line.mean(axis=0).astype(np.float32)
        extent = max(1.4 * float(np.ptp(line, axis=0).max()), 10.0)
        scale_mm = 2.0 * extent / (1 - 2 * self.config.padding_ratio)
        return center, float(scale_mm)

    @staticmethod
    def get_clean_source_crown(vertices: np.ndarray, faces: np.ndarray):
        """复用 SindreMesh.clean 清理源冠退化面，不移动任何有效顶点。

        仅在原质量门禁所用归一化面积阈值触发时清理。保留原索引，
        避免重新归一化产生坐标漂移；边界、自交、连通性仍由原门禁验证。
        """
        v, f = np.asarray(vertices), np.asarray(faces)
        if not len(f) or not len(v):
            return v, f
        span = float(np.ptp(v, axis=0).max())
        if span <= 1e-6:
            return v, f
        normalized = (v.astype(np.float64) - v.astype(np.float64).mean(0)) / span
        triangles = normalized[f]
        area2 = np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0],
                                        triangles[:,2]-triangles[:,0]), axis=1)
        if not (area2 <= 1e-12).any():
            return v, f
        from sindre.utils3d.sindremesh import SindreMesh
        mesh = SindreMesh([normalized, f])
        mesh.vertex_labels = np.arange(len(v), dtype=np.int64)
        mesh.clean()
        if not len(mesh.faces):
            raise ValueError("源冠退化面清理后为空")
        ids = np.asarray(mesh.vertex_labels, dtype=np.int64).reshape(-1)
        # clean() 只重索引、不移动顶点；显式使用原始毫米坐标。
        return v[ids].copy(), np.asarray(mesh.faces, dtype=f.dtype)

    def get_open_crown(
        self, vertices: np.ndarray, faces: np.ndarray, margin_line: np.ndarray, *,
        cut_closed: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """获得真正开放的冠体曲面，优先复用 SindrePy MeshLib。

        Args:
            vertices: 输入牙冠顶点 [V,3]。
            faces: 三角面片 [F,3]。
            margin_line: 指定颈缘线 [M,3]，毫米。
            cut_closed: 是否允许从封底冠沿真实颈缘线裁剪。

        Returns:
            (开放冠顶点, 开放冠面片)；拒绝边界贴合误差过大病例。

        Raises:
            ValueError: 无有效开放边界或自动裁剪无法确定正确冠体。
        """
        v = np.asarray(vertices, dtype=np.float32)
        f = np.asarray(faces, dtype=np.int32)
        margin = np.asarray(margin_line, dtype=np.float32)
        from .losses import CrownFDGLoss

        v, f = self.get_clean_source_crown(v, f)
        boundary = self.get_boundary_indices(
            torch.from_numpy(f).long(), len(v),
        )
        if len(boundary):
            error = CrownFDGLoss().get_margin_loss(
                torch.from_numpy(v), torch.from_numpy(f).long(),
                torch.from_numpy(margin),
            )["max_distance_mm"]
            if float(error) > self.config.max_refine_distance_mm:
                raise ValueError(
                    f"原始开放冠边界距离颈缘线 {float(error):.3f} mm 偏大，"
                    "请核实标注是否与 Mesh 同坐标"
                )
            return v, f
        if not cut_closed:
            raise ValueError("输入是闭合冠且 cut_closed=False，无法生成开放 FDG")
        from sindre.utils3d.core.algorithm import cut_mesh_by_meshlib

        parts = cut_mesh_by_meshlib(
            v, f, margin, get_bigger_part=False, smooth_boundary=False,
        )
        candidates = []
        for part_v, part_f in ((parts[0], parts[1]), (parts[2], parts[3])):
            pv = np.asarray(part_v, dtype=np.float32)
            pf = np.asarray(part_f, dtype=np.int32)
            if pv.ndim != 2 or pv.shape[1] != 3 or pf.ndim != 2 or pf.shape[1] != 3 or not len(pf):
                continue
            pv, pf = self.get_clean_source_crown(pv, pf)
            boundary = self.get_boundary_indices(torch.from_numpy(pf).long(), len(pv)).numpy()
            if not len(boundary):
                continue
            height = float(np.quantile(pv[:, 2], 0.9) - margin[:, 2].mean())
            if height <= 1e-4:
                continue
            error = CrownFDGLoss().get_margin_loss(
                torch.from_numpy(pv), torch.from_numpy(pf).long(), torch.from_numpy(margin),
            )
            if float(error["max_distance_mm"]) <= self.config.max_refine_distance_mm:
                candidates.append((height, pv, pf))
        if not candidates:
            raise ValueError("裁剪后没有可靠冠向开放曲面")
        candidates.sort(key=lambda item: item[0], reverse=True)
        if len(candidates) > 1 and candidates[0][0] - candidates[1][0] < 0.1:
            raise ValueError("两个裁剪侧均接近冠向，无法可靠选择外冠")
        return candidates[0][1], candidates[0][2]

    def get_verified_open_crown(self, vertices, faces, margin):
        """严格源冠门禁；仅失败时尝试保形修复，绝不放宽边界/自交检查。

        Args:
            vertices: 原始毫米坐标冠体。
            faces: 原始三角面。
            margin: 真实颈缘采样。

        Returns:
            通过严格质量检查的开放冠，原先合格结果保持不变。
        """
        try:
            v, f = self.get_open_crown(vertices, faces, margin)
            self.get_mesh_quality(v, f)
            return v, f
        except ValueError as original_error:
            # 只修复原本开放的源冠；不把封闭冠整体当作外冠修复。
            raw_v = np.asarray(vertices, dtype=np.float64)
            raw_f = np.asarray(faces, dtype=np.int64)
            edges = np.sort(np.concatenate((raw_f[:, [0,1]], raw_f[:, [1,2]],
                                             raw_f[:, [2,0]])), axis=1)
            _, counts = np.unique(edges, axis=0, return_counts=True)
            if not (counts == 1).any():
                raise
            from sindre.utils3d.sindremesh import SindreMesh
            from .losses import CrownFDGLoss
            from meshlib import mrmeshpy as mr, mrmeshnumpy as mn

            reference_v, reference_f = self.get_clean_source_crown(raw_v, raw_f)
            reference = SindreMesh([reference_v, reference_f])
            origin = raw_v.mean(axis=0)
            span = float(np.ptp(raw_v, axis=0).max())
            if not np.isfinite(span) or span <= 1e-6:
                raise original_error
            for method in ("basic", "meshlib_degeneracies", "auto"):
                try:
                    if method == "meshlib_degeneracies":
                        native = mn.meshFromFacesVerts(raw_f.astype(np.int32),
                            ((raw_v-origin)/span).astype(np.float32))
                        if native.topology.numValidFaces() != len(raw_f):
                            raise ValueError("MeshLib 输入面片损失")
                        params = mr.FixMeshDegeneraciesParams()
                        params.maxDeviation = .01 / span
                        params.tinyEdgeLength = .01 / span
                        params.mode = mr.FixMeshDegeneraciesParams.Mode.Decimate
                        mr.fixMeshDegeneracies(native, params)
                        native.pack()
                        cv = np.asarray(mn.getNumpyVerts(native), dtype=np.float64)*span+origin
                        cf = mn.getNumpyFaces(native.topology)
                    else:
                        repaired = SindreMesh([raw_v, raw_f]).fix_mesh(method=method)
                        cv, cf = repaired.vertices, repaired.faces
                    cv, cf = self.get_open_crown(cv, cf, margin, cut_closed=False)
                    self.get_mesh_quality(cv, cf)
                    margin_error = CrownFDGLoss().get_margin_loss(
                        torch.as_tensor(cv).float(), torch.as_tensor(cf).long(),
                        torch.as_tensor(margin).float())["max_distance_mm"]
                    if float(margin_error) > .25:
                        raise ValueError("修复后颈缘最大偏差超过0.25mm")
                    candidate = SindreMesh([cv, cf])
                    # 双向采样真实三角表面，避免仅通过拓扑却破坏牙面。
                    for target, vv, ff in ((reference, cv, cf), (candidate, reference_v, reference_f)):
                        ids = np.linspace(0, len(vv)-1, min(2048, len(vv)), dtype=int)
                        mids = np.linspace(0, len(ff)-1, min(2048, len(ff)), dtype=int)
                        samples = np.concatenate((vv[ids], vv[ff[mids]].mean(axis=1)))
                        _, distance = target.get_closest_point(samples, method="meshlib", return_distance=True)
                        if not np.isfinite(distance).all() or float(distance.max()) > .05:
                            raise ValueError("修复改变源冠表面超过0.05mm")
                    log.info("源冠保形修复通过: %s", method)
                    return cv, cf
                except (ValueError, RuntimeError) as exc:
                    log.warning("源冠修复候选 %s 拒绝: %s", method, exc)
            raise original_error

    def get_fdg(
        self, vertices: np.ndarray, faces: np.ndarray, margin_line: np.ndarray,
        *, cut_closed: bool = True,
    ) -> dict:
        """复用官方 O-Voxel 将开放冠转换为 FDG 训练标签。

        Args:
            vertices: 局部毫米坐标下的牙冠顶点 [V,3]。
            faces: 对应三角面 [F,3]。
            margin_line: 真实非平面颈缘线 [M,3]，局部毫米坐标。
            cut_closed: 输入封底 Mesh 时，是否尝试 SindrePy MeshLib 裁剪。

        Returns:
            包含 coords、dual_offsets、intersected 与毫米坐标恢复参数的字典。

        Raises:
            ValueError: 非流形、边界不符、坐标越界或无效训练标签。
        """
        from o_voxel.convert import mesh_to_flexible_dual_grid

        v = np.asarray(vertices, dtype=np.float32)
        f = np.asarray(faces, dtype=np.int32)
        line = np.asarray(margin_line, dtype=np.float32)
        if f.ndim != 2 or f.shape[1] != 3 or len(f) == 0:
            raise ValueError("faces 必须为非空 [F,3]")
        if f.min() < 0 or f.max() >= len(v):
            raise ValueError("faces 存在越界索引")
        if (f[:, 0] == f[:, 1]).any() or (f[:, 1] == f[:, 2]).any() or (f[:, 0] == f[:, 2]).any():
            raise ValueError("Mesh 存在退化三角面索引")
        v, f = self.get_open_crown(v, f, line, cut_closed=cut_closed)
        # 若原始输入是闭合冠，裁剪可能引入少量顶点；统一重新计算 FDG 帧。
        center, scale_mm = self.get_condition_frame(line)

        normalized = (v - center[None]) / scale_mm
        if not np.isfinite(normalized).all() or np.abs(normalized).max() > 0.499:
            raise ValueError(
                "设计冠超出由颈缘线确定的 FDG v2 空间；"
                "请核实局部方向、颈缘线及真实冠尺寸"
            )
        coords, dual_vertices, intersected = mesh_to_flexible_dual_grid(
            torch.from_numpy(normalized).float(),
            torch.from_numpy(f).int(),
            grid_size=self.config.resolution,
            aabb=self.AABB,
            face_weight=self.config.face_weight,
            boundary_weight=self.config.boundary_weight,
            regularization_weight=self.config.regularization_weight,
        )
        coords = coords.detach().cpu().to(torch.int32)
        dual_vertices = dual_vertices.detach().cpu().float()
        intersected = intersected.detach().cpu().bool()
        if (coords.ndim != 2 or coords.shape[1] != 3 or not len(coords)
                or dual_vertices.shape != coords.shape
                or intersected.shape != coords.shape):
            raise ValueError("O-Voxel 返回的 FDG 标签维度不一致")
        if not torch.isfinite(dual_vertices).all():
            raise ValueError("FDG 双顶点含 NaN/Inf")
        if (coords < 0).any() or (coords >= self.config.resolution).any():
            raise ValueError("O-Voxel 返回 FDG 坐标越界")
        if torch.unique(coords, dim=0).shape[0] != coords.shape[0]:
            raise ValueError("O-Voxel 返回重复 FDG 坐标，禁止写入含冲突标签的数据库")
        offsets = dual_vertices * self.config.resolution - coords.float()
        if DEBUG:
            log.info("FDG cells=%d, resolution=%d, margin=%d",
                     len(coords), self.config.resolution, len(line))
        return {
            "coords": coords.numpy(),
            "dual_offsets": offsets.numpy(),
            "intersected": intersected.numpy().astype(np.uint8),
            "center_mm": center,
            "scale_mm": scale_mm,
            "margin_line_mm": line.copy(),
            "resolution": self.config.resolution,
        }

    def get_mesh(
        self,
        fdg: dict,
        *,
        dual_offsets: Tensor | None = None,
        intersected_logits: Tensor | None = None,
        split_weight: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """调用原生 O-Voxel 将 FDG 特征解码成开放牙冠 Mesh。

        Args:
            fdg: 含 coords、intersected、center_mm、scale_mm 的 FDG 字典。
            dual_offsets: 可选模型预测的相对双顶点偏移 [N,3]。
            intersected_logits: 可选模型预测的交线 logits [N,3]。
            split_weight: 可选 FDG 四边形拆分权重。

        Returns:
            (局部毫米 Mesh 顶点, 三角面片索引)。

        Raises:
            RuntimeError: 缺少 CUDA 原生 O-Voxel 解码环境。
            ValueError: 预测与 FDG coords 的索引/维度不一致。
        """
        from o_voxel.convert import flexible_dual_grid_to_mesh

        if not torch.cuda.is_available():
            raise RuntimeError(
                "O-Voxel FDG 网格提取使用 CUDA hashmap；当前环境没有 CUDA。"
                "开放冠的 get_fdg/边界 Loss 可在 CPU 测试，但 get_mesh 需要 CUDA。"
            )
        device = torch.device("cuda")
        coords = torch.as_tensor(fdg["coords"], dtype=torch.int32, device=device)
        offsets = (
            torch.as_tensor(fdg["dual_offsets"], dtype=torch.float32, device=device)
            if dual_offsets is None else dual_offsets.to(device=device, dtype=torch.float32)
        )
        if offsets.shape != coords.shape:
            raise ValueError("预测 dual_offsets 必须为 [N,3]，N 与 FDG coords 相同")
        if intersected_logits is None:
            flags = torch.as_tensor(fdg["intersected"], device=device).bool()
        else:
            if intersected_logits.shape != coords.shape:
                raise ValueError("intersected_logits 必须为 [N,3]")
            flags = intersected_logits.to(device).sigmoid() > 0.5
        if split_weight is not None:
            split_weight = split_weight.to(device=device, dtype=torch.float32)
        vertices, faces = flexible_dual_grid_to_mesh(
            coords, offsets, flags,
            split_weight=split_weight,
            aabb=torch.as_tensor(self.AABB, dtype=torch.float32, device=device),
            grid_size=int(fdg["resolution"]),
            train=False,
        )
        # 返回毫米坐标；不要在这里 snap 到目标线，先评估自然预测误差。
        vertices = vertices * float(fdg["scale_mm"]) + torch.as_tensor(
            fdg["center_mm"], device=vertices.device, dtype=vertices.dtype
        )[None]
        # O-Voxel 的活跃体素可能没有参与面片，输出 CAD 网格只保留被引用的顶点。
        faces = faces.long()
        if faces.numel():
            used, remap = torch.unique(
                faces.reshape(-1), sorted=True, return_inverse=True,
            )
            vertices = vertices[used]
            faces = remap.reshape(-1, 3)
        return vertices, faces

    @staticmethod
    def get_roundtrip_geometry(
        vertices: np.ndarray, faces: np.ndarray, margin: np.ndarray,
        decoded_vertices: Tensor, decoded_faces: Tensor,
    ) -> dict:
        """评估原生 FDG 曲面保真度，拓扑单独记录。

        Returns:
            双向采样表面 P95、采样最大误差、真实颈缘到解码表面的
            最大采样距离及拓扑状态。单位 mm，非精确 Hausdorff。
        """
        from sindre.utils3d.sindremesh import SindreMesh
        from cumesh import CuMesh

        v = decoded_vertices.detach().cpu().numpy()
        f = decoded_faces.detach().cpu().numpy().astype(np.int64)
        if (v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all()
                or f.ndim != 2 or f.shape[1] != 3 or not len(f)
                or f.min() < 0 or f.max() >= len(v)):
            raise ValueError("FDG 解码网格为空或含非法坐标/索引")
        edges = np.sort(np.concatenate((f[:, [0,1]], f[:, [1,2]], f[:, [2,0]])), axis=1)
        _, counts = np.unique(edges, axis=0, return_counts=True)
        nonmanifold = int((counts > 2).sum())
        metrics = {"nonmanifold_edges": nonmanifold, "boundary_edges": int((counts == 1).sum()),
                   "topology_pass": False}
        try:
            CrownFDG.get_mesh_quality(v, f)
            metrics["topology_pass"] = True
        except ValueError:
            pass
        # 仅为 MeshLib 最近表面查询拆分非流形边，不删面、不修改标签。
        if nonmanifold:
            mesh = CuMesh()
            mesh.init(decoded_vertices.detach().clone().float().contiguous(),
                      decoded_faces.detach().clone().int().contiguous())
            mesh.repair_non_manifold_edges()
            qv, qf = mesh.read()
            if len(qf) != len(f):
                raise ValueError("几何查询代理改变原始解码面片数量")
            v, f = qv.detach().cpu().numpy(), qf.detach().cpu().numpy()
        original, decoded = SindreMesh([vertices, faces]), SindreMesh([v, f])
        for name, target, points in (("reference_to_decoded", decoded, vertices),
                                     ("decoded_to_reference", original, v)):
            ids = np.linspace(0, len(points)-1, min(1024, len(points)), dtype=int)
            _, distances = target.get_closest_point(points[ids], method="meshlib", return_distance=True)
            metrics[name+"_p95_mm"] = float(np.quantile(distances, .95))
            metrics[name+"_sample_max_mm"] = float(np.max(distances))
        line = np.asarray(margin)
        dense = np.concatenate([line*(1-t)+np.roll(line,-1,axis=0)*t
                                for t in np.linspace(0,1,8,endpoint=False)])
        _, distances = decoded.get_closest_point(dense, method="meshlib", return_distance=True)
        metrics["margin_to_surface_max_mm"] = float(np.max(distances))
        metrics["surface_p95_mm"] = max(metrics["reference_to_decoded_p95_mm"],
                                        metrics["decoded_to_reference_p95_mm"])
        metrics["surface_sample_max_mm"] = max(metrics["reference_to_decoded_sample_max_mm"],
                                               metrics["decoded_to_reference_sample_max_mm"])
        if not all(np.isfinite(value) for value in metrics.values()):
            raise ValueError("FDG 几何误差包含非有限值")
        return metrics

    def refine_margin(
        self, vertices: Tensor, faces: Tensor, margin_line: Tensor
    ) -> Tensor:
        """有限距离内微调开放冠的边界顶点，不改变面片拓扑。

        Args:
            vertices: 模型生成的局部毫米 Mesh 顶点。
            faces: 对应三角面。
            margin_line: 同坐标系的目标颈缘线。

        Returns:
            经有限位移修正的顶点副本；非边界顶点不变。

        Raises:
            ValueError: 输入不是开放冠或颈缘线无效。
        """
        with torch.no_grad():
            refined = vertices.detach().clone()
            boundary_ids = self.get_boundary_indices(faces, len(refined))
            if not len(boundary_ids):
                raise ValueError("Mesh 没有开放边界，无法轻微修整到颈缘线")
            margin_line = torch.as_tensor(
                margin_line, device=refined.device, dtype=refined.dtype,
            )
            if margin_line.ndim != 2 or margin_line.shape[-1] != 3 or len(margin_line) < 3:
                raise ValueError("margin_line 必须为 [M,3]")
            if not torch.isfinite(margin_line).all():
                raise ValueError("margin_line 含 NaN/Inf")
            targets = self._sample_margin(margin_line)
            distances = torch.cdist(refined[boundary_ids][None], targets[None])[0]
            dist, closest = distances.min(dim=1)
            to_target = targets[closest] - refined[boundary_ids]
            step = to_target * self.config.refine_strength
            step = step * (
                self.config.max_refine_step_mm /
                torch.linalg.vector_norm(step, dim=1, keepdim=True).clamp_min(1e-9)
            ).clamp(max=1.0)
            step[dist > self.config.max_refine_distance_mm] = 0
            refined[boundary_ids] += step
            return refined

    def _sample_margin(self, margin_line: Tensor) -> Tensor:
        # 周期性曲线，不依赖端点重复；用于损失和推理微调，保持 Torch 梯度。
        fractions = torch.arange(
            self.config.margin_samples_per_segment,
            device=margin_line.device, dtype=margin_line.dtype,
        ) / self.config.margin_samples_per_segment
        following = margin_line.roll(-1, dims=0)
        samples = (
            margin_line[:, None, :] * (1 - fractions[None, :, None])
            + following[:, None, :] * fractions[None, :, None]
        )
        return samples.reshape(-1, 3)

    @staticmethod
    def show(
        vertices: np.ndarray, faces: np.ndarray, margin_line: np.ndarray,
        *, screenshot: str | Path,
    ) -> Path:
        """DEBUG：透明开放冠 + 红色颈缘线，方便肉眼检查是否选错冠底。"""
        import vedo

        path = Path(screenshot)
        path.parent.mkdir(parents=True, exist_ok=True)
        mesh = vedo.Mesh([vertices, faces]).c("#b5c7d7").alpha(0.65)
        line = np.asarray(margin_line, dtype=np.float32)
        curve = vedo.Line(np.concatenate([line, line[:1]], axis=0)).c("#ef4444").lw(4)
        plotter = vedo.Plotter(offscreen=True, size=(1000, 800), bg="#f7f9fb")
        try:
            plotter.show(mesh, curve, axes=1, interactive=False)
            plotter.screenshot(str(path))
        finally:
            plotter.close()
        return path

    @staticmethod
    def augment_crown_size(
        vertices: np.ndarray,
        faces: np.ndarray,
        margin_line: np.ndarray,
        size_mm: np.ndarray,
        scales: tuple[float, float, float],
    ) -> tuple[np.ndarray, np.ndarray]:
        """对开放冠做保持颈缘线固定的条件尺寸增强。

        仅改变目标冠的冠身形态，牙弓、颈缘线和 DINOv3 输入不变。
        对应的 MD/BL/H 与新 FDG 标签同时更新，保证条件与 GT 成对。

        Args:
            vertices: 局部毫米坐标的开放冠顶点，形状为 [V,3]。
            faces: 目标冠三角面，形状为 [F,3]。
            margin_line: 真实颈缘线，形状为 [M,3]。
            size_mm: 原始设计的近远中、颊舌、高度，形状为 [3]。
            scales: 三个轴独立的目标冠尺寸比例。

        Returns:
            (增强顶点, 对应的新 MD/BL/H 尺寸)，不修改传入数组。

        Raises:
            ValueError: 输入几何、比例或增强后的尺寸非法。
        """
        from scipy.spatial import cKDTree

        verts = np.asarray(vertices, dtype=np.float32)
        faces = np.asarray(faces, dtype=np.int64)
        margin = np.asarray(margin_line, dtype=np.float32)
        size = np.asarray(size_mm, dtype=np.float32)
        factors = np.asarray(scales, dtype=np.float32)
        if (verts.ndim != 2 or verts.shape[1] != 3 or
                margin.ndim != 2 or margin.shape[1] != 3 or len(margin) < 3 or
                size.shape != (3,) or factors.shape != (3,) or
                not np.isfinite(verts).all() or not np.isfinite(margin).all() or
                not np.isfinite(size).all() or (size <= 0).any() or
                not np.isfinite(factors).all() or (factors < 0.75).any() or
                (factors > 1.25).any()):
            raise ValueError("尺寸增强要求有效的开放冠、颈缘线和 0.75~1.25 的缩放比例")
        # 将非平面颈缘曲线加密：边缘上的形变为0，越远离边缘作用越强。
        samples = np.concatenate([
            margin[:, None, :] * (1 - t) + np.roll(margin, -1, axis=0)[:, None, :] * t
            for t in np.linspace(0, 1, 8, endpoint=False)
        ], axis=1).reshape(-1, 3)
        distances = cKDTree(samples).query(verts, workers=-1)[0].astype(np.float32)
        distance_weight = np.clip(distances / 2.0, 0.0, 1.0)
        blend = distance_weight ** 2 * (3 - 2 * distance_weight)
        # 开放冠真正的拓扑边界顶点保持不变，避免非平面颈缘漂移。
        boundary = CrownFDG.get_boundary_indices(
            torch.from_numpy(faces.copy()), len(verts),
        ).cpu().numpy()
        if len(boundary) == 0:
            raise ValueError("增强前必须提供开放冠，闭合 Mesh 先沿颈缘线裁剪")
        blend[boundary] = 0.0
        center = margin.mean(axis=0)
        augmented = verts + (verts - center) * (factors - 1)[None, :] * blend[:, None]
        augmented[boundary] = verts[boundary]
        # 与 CrownViews.get_size 对齐：MD/BL 为全宽，H 为颈缘线均值到冠顶，
        # 不能把 H 错当作 Z 方向完整 bounding-box 高度。
        new_extent = np.array([
            np.ptp(augmented[:, 0]),
            np.ptp(augmented[:, 1]),
            augmented[:, 2].max() - center[2],
        ], np.float32)
        # 尺寸标签直接从增强后的真实几何测量，不沿用可能有误的原尺寸。
        updated_size = new_extent
        if not np.isfinite(augmented).all() or (updated_size <= 0).any():
            raise ValueError("尺寸增强产生非法顶点/长宽高")
        return augmented.astype(np.float32), updated_size.astype(np.float32)


    @staticmethod
    def get_environment_surfaces(
        case: object,
        target_vertices: np.ndarray,
        *,
        padding_mm: float = 3.0,
        require_opposite: bool = True,
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """提取目标冠附近的同颌邻牙与对颌曲面用于碰撞检测。

        所有 Mesh 均变换至与 FDG 目标冠相同的局部毫米坐标；
        只取局部相交的三角面，不把当前牙预备体误作邻牙。

        Args:
            case: process.DentalCase 原始病例对象（含标签、方向和对颌）。
            target_vertices: 局部坐标下的原始开放冠顶点 [V,3]。
            padding_mm: 冠体周围用于检索邻牙和对颌的安全包围盒扩张。

        Returns:
            以 adjacent_FDI 和 opposing 为键的局部三角网格字典。

        Raises:
            ValueError: 原始病例缺少对颌扫描、轴或邻牙标签无效。
        """
        if padding_mm < 0:
            raise ValueError("padding_mm 不能为负")
        if require_opposite and getattr(case, "opposite_vertices", None) is None:
            raise ValueError(
                "尺寸增强需要完整对颌扫描才能检查咬合；缺少 opposite_mesh，"
                "请补齐数据或显式设置 collision_check=False"
            )
        target = np.asarray(target_vertices, dtype=np.float32)
        if target.ndim != 2 or target.shape[1] != 3 or not len(target):
            raise ValueError("target_vertices 必须为有效的局部 [V,3]")
        from .views import transform_points

        world_to_local = case.world_to_local_transform
        # 包围盒还需覆盖下一步最大 20% 的尺寸增强位移，不能只按
        # 当前冠的固定 3mm 裁剪，否则大型磨牙可能漏掉新碰撞。
        # 本地 FDG 原点位于颈缘线中心，增强位移围绕这个原点增长。
        max_radius = float(np.linalg.norm(target, axis=1).max())
        padding = max(padding_mm, 0.25 * max_radius + 1.0)
        lower = target.min(axis=0) - padding
        upper = target.max(axis=0) + padding

        def crop(vertices: np.ndarray, faces: np.ndarray):
            """以三角面 AABB 拾取邻近曲面，再压缩未用顶点。"""
            verts = transform_points(
                np.asarray(vertices, dtype=np.float32), world_to_local
            ).astype(np.float32)
            tris = np.asarray(faces, dtype=np.int64)
            if len(tris) == 0:
                return None
            triangle_points = verts[tris]
            include = np.all(
                (triangle_points.min(axis=1) <= upper)
                & (triangle_points.max(axis=1) >= lower), axis=1,
            )
            filtered = tris[include]
            if not len(filtered):
                return None
            unique, inverse = np.unique(filtered.reshape(-1), return_inverse=True)
            return verts[unique], inverse.reshape(-1, 3).astype(np.int64)

        surfaces = {}
        labels = np.asarray(case.fdi_labels, dtype=np.int64)
        if not getattr(case, "labels_known", True):
            # 无分割时使用完整可观察扫描，不能伪造邻牙 FDI；
            # 检测结果可能包含预备体接触，保持保守验收。
            surface = crop(case.vertices, case.faces)
            if surface is not None:
                surfaces["same_jaw_unsegmented"] = surface
        for fdi in case.valid_fdi:
            if not getattr(case, "labels_known", True) or int(fdi) == int(case.target_fdi):
                continue
            # 以 >=2/3 的牙位一致性保留标注交界处三角面，
            # 避免简单的全同标签筛选漏掉真实邻接面。
            face_mask = (labels[case.faces] == fdi).sum(axis=1) >= 2
            cropped = crop(case.vertices, case.faces[face_mask])
            if cropped is not None:
                surfaces[f"adjacent_{fdi}"] = cropped
        if getattr(case, "opposite_vertices", None) is not None:
            opposing = crop(case.opposite_vertices, case.opposite_faces)
            if opposing is not None:
                surfaces["opposing"] = opposing
        return surfaces

    @staticmethod
    def get_collision_status(
        vertices: np.ndarray,
        faces: np.ndarray,
        environment: dict[str, tuple[np.ndarray, np.ndarray]],
    ) -> dict[str, dict[str, float | bool]]:
        """复用 SindrePy MeshLib 精确三角相交检查。

        开放 Mesh 无法可靠获得实体穿透深度；检测到相交/接触就标记为冲突，
        原有接触区域无法比较深度时禁止生成新的尺寸增强标签。

        Args:
            vertices: 局部毫米开放冠顶点 [V,3]。
            faces: 对应三角面 [F,3]。
            environment: get_environment_surfaces 返回的邻牙/对颌曲面。

        Returns:
            各环境网格的 collision 与非负 surface_distance_mm。

        Raises:
            ValueError: 表面拓扑不适于碰撞计算。
            ImportError: 运行环境尚未安装 SindrePy/MeshLib。
        """
        if not environment:
            return {}
        from sindre.utils3d.core.dental.utils import (
            AdjacentCollisionDetector,
        )

        detector = AdjacentCollisionDetector(
            np.asarray(vertices, dtype=np.float64),
            np.asarray(faces, dtype=np.int64),
            environment,
            solid=False,
        )
        checked = detector.query(clearance=0.05, all_contacts=False)
        return {
            item["neighbor"]: {
                "collision": bool(item["collision"]),
                "within_clearance": bool(item["within_clearance"]),
                "surface_distance_mm": float(item["surface_distance"]),
            }
            for item in checked["neighbors"]
        }


    @staticmethod
    def get_mesh_quality(vertices: np.ndarray, faces: np.ndarray) -> dict:
        """严格验证开放单冠的三角拓扑、自交和单一闭合颈缘边界。

        Args:
            vertices: 局部毫米坐标顶点 [V,3]。
            faces: 三角面 [F,3]。

        Returns:
            连通面数量、开放边界环数量及自交计数；异常直接报错。
        """
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        from sindre.utils3d.sindremesh import SindreMesh

        v = np.asarray(vertices, dtype=np.float64)
        f = np.asarray(faces, dtype=np.int64)
        if (v.ndim != 2 or v.shape[1] != 3 or len(v) < 3
                or f.ndim != 2 or f.shape[1] != 3 or not len(f)
                or not np.isfinite(v).all() or (f < 0).any()
                or (f >= len(v)).any()):
            raise ValueError("单冠网格缺少有效有限坐标或三角面")
        span = float(np.ptp(v, axis=0).max())
        if span < 1e-6:
            raise ValueError("单冠网格尺度过小")
        normalized = (v - v.mean(0)) / span
        triangles = normalized[f]
        areas = np.linalg.norm(
            np.cross(triangles[:, 1] - triangles[:, 0],
                     triangles[:, 2] - triangles[:, 0]), axis=1,
        )
        if (areas <= 1e-12).any():
            raise ValueError("单冠包含退化三角面")
        if len(np.unique(np.sort(f, axis=1), axis=0)) != len(f):
            raise ValueError("单冠包含重复三角面")

        edges = np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]))
        unique, inverse, counts = np.unique(
            np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True,
        )
        signs = np.where(edges[:, 0] < edges[:, 1], 1., -1.)
        balance = np.bincount(inverse, weights=signs, minlength=len(unique))
        if (counts > 2).any() or (balance[counts == 2] != 0).any():
            raise ValueError("单冠存在非流形边或三角面绕向不一致")
        boundary = unique[counts == 1]
        if not len(boundary):
            raise ValueError("生成冠必须具有开放颈缘边界")
        boundary_ids, inverse_boundary = np.unique(
            boundary.reshape(-1), return_inverse=True,
        )
        if (np.bincount(inverse_boundary, minlength=len(boundary_ids)) != 2).any():
            raise ValueError("单冠开放边界含分叉或断边")
        boundary_local = inverse_boundary.reshape(-1, 2)
        boundary_graph = coo_matrix((
            np.ones(len(boundary) * 2),
            (np.concatenate((boundary_local[:, 0], boundary_local[:, 1])),
             np.concatenate((boundary_local[:, 1], boundary_local[:, 0]))),
        ), shape=(len(boundary_ids), len(boundary_ids)))
        loops = connected_components(boundary_graph, directed=False, return_labels=False)
        if loops != 1:
            raise ValueError(f"单冠需要唯一颈缘环，实际有 {loops} 个")

        ordered = np.argsort(inverse, kind="stable")
        starts = (np.cumsum(counts) - counts)[counts == 2]
        face_ids = np.tile(np.arange(len(f)), 3)
        left, right = face_ids[ordered[starts]], face_ids[ordered[starts + 1]]
        face_graph = coo_matrix(
            (np.ones(len(left)), (left, right)), shape=(len(f), len(f)),
        )
        components = connected_components(face_graph, directed=False, return_labels=False)
        if components != 1:
            raise ValueError(f"单冠出现 {components} 个不连通的表面")

        intersecting = SindreMesh([normalized.astype(np.float32), f.astype(np.int32)]).get_self_intersections(method="meshlib")
        if len(intersecting):
            raise ValueError(f"单冠存在 {len(intersecting)} 组自相交面片")
        return {
            "connected_components": int(components),
            "boundary_loops": int(loops),
            "boundary_vertices": int(len(boundary_ids)),
            "self_intersections": 0,
        }

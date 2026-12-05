# CrownDeformer — 独立几何牙冠变形

本模块是模板几何适配实验，不属于 ToothForge3D 端到端 AI 生成流程，不作为 AI 推理回退。

## 使用方式

```python
from src.crown_deform import CrownDeformer

deformer = CrownDeformer(template_vertices, template_faces)
result = deformer.generate(
    margin_line,
    preparation_points=preparation_points,
    neighbor_points={25: mesial_points, 27: distal_points},
)
vertices, faces = result["vertices"], result["faces"]
```

- 输入：开放的单连通模板冠网格，目标颈缘线，选填预备体与邻牙点云。
- 单位：mm。颈缘、预备体、邻牙须处于同一个目标坐标系。
- 输出：最终三角网格，初始对齐网格、V3 网格、正反向候选及几何诊断。
- `adapt=False` 只执行 V3 颈缘变形，不执行 V4 冠高与倾斜优化。
- 不需要 AI 模型、训练权重、训练数据库、Runner 或 CUDA。依赖 NumPy、SciPy 与 SindrePy 的 MeshLib 自交检测。
- 保留模板三角面连接；无合格候选时抛出异常。无可靠冠向信息时返回 `direction_requires_review`。
- 研究指标不代表临床精确咬合、碰撞、厚度或内冠适配已经通过。

## 实验基线

V4：20/20 原有验证病例严格拓扑通过；颈缘最大偏差均值 0.00682 mm；表面 P95 均值 1.58307 mm，20/20 较 V3 改善。

原始实验：https://github.com/SindreYang/ToothForge3D/actions/runs/47078118033

`tests/template_geometric_pilot.py` 负责数据加载、导出、真实参考冠误差评估和 V4 封装前后文件一致性检查。模块不接收真实参考冠。

# ToothForge3D

基于 SindrePy 和 O-Voxel / FDG 的**专用开放牙冠生成**研究工程。目标是给定真实牙颌、FDI、颈缘线，自动生成 CAD 可编辑的开放牙冠；**MD、BL、H 为可选设计约束**，用户不知道时由模型先估计，生成后再测量真实尺寸。

> 当前代码已包含轻量网络、成对数据增强、训练与推理接口；**尚未在真实 4090、O-Voxel CUDA 与独立病例上完成端到端实测**。不要将代码实现等同于已验证的牙冠生成精度。

## 当前研发原则（2026-12-04）

以端到端 AI 生成牙冠为核心，允许 FDG 中间网格存在可修复缺陷，优先使用 CuMesh / SindrePy 进行保护颈缘的几何后处理；暂缓 FDG 真值拓扑优化，不新增可学习四边形拆分权重，保留历史权重，优先研究渲染监督。最终输出仍须严格验收。详见[牙冠生成研发原则](docs/fdg_generation_strategy.md)，后续研发取舍以该文档为准。

## 目录职责

| 文件 | 职责 |
| --- | --- |
| `src/model.py` | **唯一网络结构文件**：SindrePy MCDG 条件编码、轻量 coarse-to-fine FDG 预测、MD/BL/H 物理尺度条件 |
| `src/train.py` | **唯一训练文件**：train/val、tqdm、BF16、Profiler、分组验证、最佳/最近权重 |
| `src/infer.py` | **唯一推理入口**：从病例 JSON 或原始 Sindre LMDB 的 `path` 读取、预测开放冠、世界坐标保存 Mesh |
| `src/datasets.py` | 仅 FDG v3 的 `FDGDataset`、训练查询采样与在线邻牙增强（不再提供 Occupancy 构建接口） |
| `src/utils.py` | 原始病例直转 O-Voxel FDG、固定颈缘线的目标冠尺寸增强、独立 LMDB 写入和边界小幅修正 |
| `src/losses.py` | **唯一 Loss 文件**：结构 BCE+Dice、offset SmoothL1、intersection BCE、MD/BL/H 实际尺寸与边界到颈缘线双向软约束 |
| `process/process.py` | 真实病例字段、FDI、局部坐标与无设计冠的推理条件构建 |
| `src/views.py` | 真实牙颌颊/舌/咬合三视图与 SindrePy DINOv3 编码；不输入设计冠 Mesh |

不采用 argparse 或命令行参数解析；所有入口均接受显式 Python 参数。公共接口的参数、返回值和异常使用中文 Google-style docstring。

## 条件与目标形态

```text
原始牙颌扫描 + opposite_mesh（仅三视图背景）
          │
          ├── FDI 牙位 + 颈缘线 + 可选 size=[MD, BL, H]（mm）
          ├── 缓存的颊/舌/咬合 DINOv3 tokens
          └── 同颌 PTv3 点云（可缺牙、裁剪、局部上下文）
                          ↓
             模型轻量 MD/BL/H 尺寸先验预测
                          ↓
             model.MCDGConditionEncoder
                          ↓
             32³ 轻量粗结构预测（含物理长宽高特征）
                          ↓
             细体素存在 + dual_offsets + intersected
                          ↓
             官方 O-Voxel FDG 网格提取
                          ↓
                 开放牙冠 Mesh
                          ↓
            软颈缘贴合 + 有限后处理
```

**长宽高是可选的三个独立参数**。用户不填时，MCDG 先用 DINOv3 三视图、FDI、颈缘线和同颌 PTv3 特征估计 MD/BL/H；用户填写时使用明确的尺寸约束。最终尺寸仍由生成的 Mesh 实测。估计值经过 Fourier 尺寸 Embedding，并用于粗结构和细体素相对位置，不把三个尺寸简化为等比例缩放。

## 为什么尺寸增强必须放在预处理？

单纯给 `size` 乘随机数、但不修改真实冠标签，会让网络收到自相矛盾的监督，最终忽略尺寸。

`utils.CrownFDG.augment_crown_size(...)` 在**真实冠生成 FDG 标签之前**，对牙冠冠身做近远中、颊舌和高度三个方向相互独立的柔性形变。边界顶点**保持固定**，其余顶点随离颈缘线的距离逐步增加形变。每个增强版本都同时生成：

- 新的 `target_vertices` 与 FDG `coords/dual_offsets/intersected` 监督；
- 与实际增强几何对应的新 `size=[MD,BL,H]`；
- **不变的** FDI、颈缘线、牙颌扫描、DINOv3 输入特征。

默认 `augment_variants=4`（1 原始 + 3 对应的尺寸增强），三个轴的变化幅度各为 ±10%。这是**监督成对增强**，不涉及训练期重新计算 FDG。

**邻牙与咬合安全门槛**：增强候选还会经过单开放边界环、连通性与自交检查；邻牙/对颌使用 0.05mm 近接触阈值作为保守拒绝条件。默认 `collision_check=True`，尺寸增强前使用真实病例的同颌牙位标签与已配准对颌扫描构建局部环境 Mesh。复用 SindrePy `AdjacentCollisionDetector(solid=False)` 和 MeshLib 检查每个增强后的牙冠是否新增邻牙/对颌三角面相交；每份增强最多尝试12次，冲突或变形产生自交时拒绝并重新采样。原始设计冠如果已存在相交/接触，则保留原始样本但**停止为该病例生成尺寸增强**，因为开放 Mesh 无法测量穿透深度，也就无法证明形变没有加重穿透。无对颌扫描或原始病例环境缺失则报错；仅接受原始病例 LMDB，不再提供 Occupancy/SDF 迁移接口。测试/实验可显式设 `collision_check=False`，**但未经检查的样本不能视为几何合格**。

`build_database` 返回的报告包含 `rejected_collision`、`skipped_augmentation` 和 `warnings`，因此碰撞筛选后每病例实际训练样本可能少于4份。该检测**只确认三角面是否相交/接触，不计算实体穿透深度、咬合力或真实动态咬合**；还需检查对颌是否在同一毫米坐标系完成配准。

在线 `FDGDataset` 每次读取均重新采样同颌邻牙、以小概率删除整颗邻牙、对同颌 XYZ 加 0.02mm 轻噪声，以及以小概率遮蔽一张缓存视图；持久 DataLoader worker 的随机数状态持续前进。**不会在线单独抖动 `size` 或颈缘线**。需要增加尺寸增强版本时，重新预处理原始冠并生成新 FDG 数据库。

## 原始坐标先验与牙弓局部坐标规范

已确认的原始数据先验。当前分支已接入 SindrePy DentalArchFrame 首版估计，真实扫描精度和鲁棒性仍待回归；未通过时须提供可信 local_frame。

### 已知数据先验

- 原始数据采用毫米单位。每份病例的世界 +Z 轴大致指向目标牙冠冠顶，与目标牙的近似插入轴、所在牙颌的咬合轴相近，但存在角度偏差；这里的冠向与实际插入运动的方向符号应明确区分。
- 原始 X、Y 轴没有固定的近远中（MD）、颊舌（BL）解剖含义，绕 Z 轴的旋转需要归一化。
- 训练库可能具有邻牙分割与 FDI 标签，但实际推理不能假设邻牙已经分割或标注牙位。目标 FDI 与颈缘线已知，不等于其他牙齿的 FDI 已知。
- 设计冠只能用于生成监督标签、测量目标尺寸和离线评价；禁止用其形态或插入轴确定正式训练输入的局部坐标系。

### 无邻牙分割时的统一方向计算

第一版保留原始 +Z = (0, 0, 1) 作为冠向先验，只估计 XY 平面内的方向并平移原点。实际推理若不满足该 Z 轴先验，须先进行外部姿态对齐或提供可靠冠向，不得直接套用。

1. 真实闭合颈缘线等弧长采样为 128 点，取采样均值 O 为局部原点。
2. 将同颌扫描投影至垂直于 Z 的平面，基于咬合侧几何、牙列轮廓或稳健的空间采样提取牙弓代表点，减少牙龈、扫描底座及离群点影响。不能简单使用全部 Mesh 顶点拟合，否则采样密度和牙龈面积可能主导结果。
3. 对代表点拟合平滑牙弓中心曲线（可采用稳健样条或其他经过真实病例验证的方法）。以颈缘中心的投影在曲线上定位目标位置，计算局部切向作为 MD 轴候选。若最近位置存在歧义，结合目标 FDI、局部几何和曲线连续性判定，而非只依赖全局 PCA。
4. 根据可辨识的牙弓内侧/外侧关系确定 +Y 指向颊侧（前牙为唇侧），再以 X = Y × Z 构造近远中轴，重新正交化并保证右手坐标系。X 表示近远中轴，不承诺所有左右侧、上下颌的 +X 都指向近中。可用目标 FDI 结合可靠的牙弓中线推断近中符号；仅凭 FDI 或无向切线不能消除 180° 歧义。
5. 邻牙分割标签存在时可以利用牙齿质心辅助曲线拟合、校验方向，但不得作为基础算法的必需条件。无标签时直接使用几何曲线方案。
6. 半牙弓优先使用可见牙弓曲线的局部切向；残缺或曲率不足时降低方向置信度。仅有预备体/颈缘线时，可用颈缘线 PCA 提供无向轴候选，但无法保证 MD/BL 身份或颊舌正负方向，尤其近圆形颈缘线。低置信度时允许用户提供局部轴或补充扫描，不得将任意方向标记为解剖方向已验证。

### 训练、预处理与推理一致性

- 训练与推理共用同一个不依赖设计冠、无需邻牙 FDI 标签的坐标构建接口。先实现方向估计及置信度，再考虑基于预备体和颈缘线对 Z 轴进行有限角度修正；原始 Z 轴偏差分布需实测，不预设固定误差范围。
- 统一保存 origin_world、local_frame、world_to_local_transform、frame_source 和方向置信度。扫描、对颌、颈缘线、目标冠及三视图相机使用同一变换；世界坐标恢复必须使用该变换的逆矩阵，不能重新计算未经重采样的颈缘线均值。
- MD、BL 尺寸沿统一局部轴测量，H 为颈缘原点到冠顶的局部 Z 高度；三视图按统一的颊/舌/咬合方向生成。不能可靠确定方向时，不应宣称 MD/BL 已经具有准确的解剖意义。
- 坐标系变化后必须重新生成三视图缓存、点云条件、FDG 标签和尺寸监督；变更坐标规范版本，重新构建训练库并训练对应权重。
- 无邻牙标签的完整推理链路还需要同步调整点云编码、场景构建及碰撞检测：不能把未知标签当成已知背景或伪造 FDI；可用显式未知标签/掩码及几何环境检测。当前分支支持省略 current_mesh.vertex_labels，使用独立未知编码 17；无分割碰撞检查使用整个局部同颌扫描，尚不能可靠区分预备体接触和邻接碰撞。
- 验收应覆盖完整、半颌、残缺及无分割牙弓，对同一病例绕原始 Z 旋转前后检查局部坐标、三视图、尺寸、FDG 的一致性，并检查世界坐标往返误差与实际冠体叠加效果。

## 全链路架构与实现规范（目标设计，部分已实现）

本节是目标设计，不将尚未完成的能力标为已实现。ToothForge3D 只保留病例组织、条件构建、FDG 数据转换、神经网络训练与推理；通用几何和牙科 CAD 优先复用 SindrePy，原生 O-Voxel 保留为 FDG 编解码后端。

### 1. 输入、输出及数据约束

| 数据 | 训练 | 推理 |
| --- | --- | --- |
| 同颌扫描三角网格、目标 FDI、颈缘线 | 必需；颈缘线可从可靠的开放设计冠边界提取作为离线标注 | 必需；真实颈缘线由上游算法或用户提供 |
| 同颌邻牙分割及 FDI 标签 | 可选辅助条件，保留已知标签 | 可选；未知标签不等于背景 |
| 对颌扫描 | 完整双颌模式必需，须与同颌同坐标系 | 可缺失时仅生成预览，缺失视图使用显式掩码；不得声称已验收咬合 |
| MD/BL/H | 由最终开放 GT 冠实测，作为监督；原始冠可随机隐藏尺寸输入，尺寸增强冠必须提供实际尺寸 | 可选，缺失时自动估计 |
| 设计冠 | 仅监督和离线评价 | 禁止输入 |
| 预备体、真实就位道、材料参数 | 可选 CAD 辅助信息，不用真实设计冠反推 | 交付闭合冠时由 CAD 流程获取或明确提供 |

原始 +Z 约为冠向，不等同于精确就位道。X/Y 无固定解剖意义。所有几何使用 mm，采用上节的 scan-only 坐标规范。模型目标为开放外冠，不生成内冠、不以神经网络代替制造验收。输入不满足完整 CAD 条件时允许返回明确标识的外冠预览。

### 2. 统一流程

| 阶段 | 职责与验收 |
| --- | --- |
| 读取病例 | Reader 读取；DentalCase 校验网格、FDI、可用标签、颈缘线、对颌配准状态，区分缺失条件和坏数据。原始数据只读。 |
| 坐标规范 | 从同颌几何和颈缘线建立统一局部轴，保留原始 Z 先验；无标签使用牙弓曲线，有标签可辅助但不得成为必要条件。保存一次刚体变换及置信度；低置信度不得冒充已验证解剖方向。 |
| 目标几何 | 从明确的颈缘线及设计冠得到单开放外冠。封闭冠裁剪后依据冠向、边界一致性和外表面语义选择保留侧，不按面积盲选。清理、检查单一连通体、单一闭合颈缘环、自交和双向边界距离。此步骤与输入条件编码隔离。 |
| 条件构建 | 同一局部坐标系下构建同颌 XYZ+Normal 点云、目标 FDI、颈缘线和三视图；三视图不含设计冠。保留相机物理尺度和有效掩码，缓存 DINOv3 tokens 及其版本。无标签采用明确的 unknown/mask，不伪造 FDI；保留局部预备体几何用于可观察条件，不能误将目标设计冠混入扫描。 |
| 离线增强 | 尺寸增强须固定真实颈缘并重新测量变形后 MD/BL/H、重建 FDG 标签；与邻牙/对颌的接触、相交、未检查状态分开记录。不把正常接触一律视为穿透。模拟真实缺牙时同步更新扫描、点云、图像；所有增强副本保留同一来源病例 ID。 |
| FDG 编码 | CrownFDG 通过官方 O-Voxel 将开放冠编码为活跃体素坐标、dual offsets、intersected。网格中心、尺度、分辨率仅依赖可观察条件，不依赖 GT 尺寸。统一配置、检查越界、偏移范围和编解码往返误差。 |
| 数据库 | 写入条件、GT、FDG 与必要坐标/版本信息。原始病例或订单分组后划分训练/验证/测试，禁止同病例跨集合；每条失败记录原因，严格模式可中止，批处理模式记录并跳过，只有数据库元数据与实际条数一致才标记完成。 |
| 在线 Dataset | 仅做查询采样、点云采样/轻噪声、模态缺失、原始冠 size dropout；不在线渲染、运行 DINOv3 或重新编码 FDG。模拟输入缺失与真实几何增强必须区分。验证固定随机种子，原始冠默认隐藏尺寸并单独评价。 |
| 网络 | 保留 MCDG + 轻量 32³ coarse + 128³ fine FDG 基线；模型输出粗细存在 logits、dual offsets、交线 logits 和自动尺寸。GT 只决定训练查询和损失，不参与条件编码或推理。局部 Cross Attention 等结构优化需待小样本拟合证明必要后引入。 |
| Loss 与训练 | 保留 BCE+Dice、SmoothL1 offset、intersection BCE、尺寸先验、颈缘及尺寸监督；FP32 loss、BF16 forward。GT 拓扑 Mesh Loss 是辅助监督，不替代自主生成验证；间隔几何 loss 需单独报告并校准实际权重。避免重复 GPU 同步，Profiler 实测后再优化。 |
| 自主验证与推理 | 仅用可观察条件生成粗细体素及拓扑；阈值/体素上限依据验证集及真实标签分布设定。O-Voxel 解码后检查空网格、拓扑、双向颈缘距离、实测尺寸、表面质量、接触。不能以 GT 拓扑上的 loss 充当生成成功率。 |
| 外冠回写及 CAD | 用同一 world_to_local_transform 的逆矩阵恢复世界坐标，复查实际叠加；外冠保留原始输出。精确就位道、内冠、材料壁厚、外冠适配及闭合装配交给 SindrePy，失败时返回诊断或独立预览，不输出伪造合格的闭合冠。 |

### 3. 文件与类职责（尽量复用现有文件）

| 位置 | 主要类/入口 | 设计 |
| --- | --- | --- |
| process/process.py | DentalCase、FDGPreprocessor | DentalCase 持有病例与统一坐标；FDGPreprocessor 编排批量病例、离线增强、编码和 LMDB 写入。保留 build_training_database 为薄入口，不再另外堆叠独立转换小函数。 |
| process/extract_simple.py、extract_6.py | 数据筛选入口 | 共用 DentalCase 的 FDI 解析规则，必要时合并筛选逻辑；不重复维护读取/写入规则。 |
| src/views.py | CrownViews | 只管理三视图相机、渲染、特征缓存；不再承担从设计冠计算局部轴、目标尺寸等职责。 |
| src/utils.py | CrownFDG、FDGConfig | 仅保留 FDG 专属配置、编码/解码及必要的局部几何张量操作；将通用网格裁剪、检查、碰撞等委托 SindrePy，批量流程归预处理器。 |
| src/datasets.py | FDGDataset | 读取已完成的 FDG 数据库、在线查询/条件采样、collate、worker 安全管理。 |
| src/model.py | MCDGConditionEncoder、LightFDGModel、LightFDGConfig | 唯一网络结构文件，不混入数据处理、CAD 或日志逻辑。 |
| src/losses.py | CrownFDGLoss、FDGLossConfig | 唯一损失文件，只有可微的几何计算保留 PyTorch 实现。 |
| src/train.py | FDGTrainer、FDGTrainingConfig、train() | 一个 Trainer 持有模型、数据加载器、优化器、调度器、验证和权重；train 为简单参数入口。 |
| src/infer.py | CrownInference、infer() | 一个推理对象复用模型、编码器及 FDG 配置；按病例推理、验收、坐标恢复和导出。infer 为一次性便捷入口，show 优先 SindreMesh。 |

不要求所有函数类化：纯数学计算、无状态且复用频率高的操作可以保留函数；有共享状态、缓存、资源生命周期或连续步骤时用类，不创建只有一个薄方法的空壳类。避免大量嵌套函数、重复 dataclass 和同义接口。统一包内相对导入与明确的公共入口，不保留旧目录兼容分支。中文 Google-style 注释说明输入单位、维度、前置条件和失败行为；不用 argparse。

### 4. SindrePy 复用清单

下列接口已在 SindrePy 源码中核对；最终调用参数与返回契约仍须在实施时以固定版本和测试确认。

| 任务 | 优先复用的实际接口 |
| --- | --- |
| 数据库存储 | sindre.lmdb.Reader / Writer |
| 网格对象及通用几何 | SindreMesh.clean、get_boundary、check、get_mesh_report、get_self_intersections、get_closest_point、apply_transform、apply_inv_transform、save、show |
| 点云采样、变换、裁剪 | SindrePCD.sample、crop、voxel_downsample、remove_outliers、apply_transform、apply_inv_transform；需要表面均匀采样时复用 sample_mesh_surface |
| MeshLib 曲线裁剪 | SindreMesh.cut_mesh、MeshCutter、cut_mesh_by_meshlib；先确认保留侧和边界契约 |
| 牙位编码 | convert_fdi2idx / convert_idx2fdi；无标签另设掩码，不将未知索引映射为牙位 |
| 环境相交、接触 | AdjacentCollisionDetector；开放扫描使用 solid=False，仅报告表面检测，不把无相交当作已证明实体无穿透 |
| 牙弓坐标 | DentalArchAlignment 可用于有 FDI 锚点的辅助方案；parameterize_points_on_xy_plane 是基础抛物线参数化，不能直接处理任意 XY 旋转的无分割牙弓。建议在 SindrePy arch 模块扩展统一无标签牙弓曲线/局部坐标接口，并先做独立几何回归。不得声称该接口已实现。 |
| 特征与权重 | SindrePy DINOv3Encoder、PointTransformerV3、attention/embedder/layers、set_global_seeds、save_checkpoint、load_checkpoint |
| 牙冠 CAD | CrownAlgorithm.get_insertion_direction、generate_inner_crown、generate_crown_from_template、get_crown_quality 等；精确内表面可评估 surface 方法，开放 AI 外冠可作为 template，adaptive 装配需通过实际回归。CrownDesignWorkflow.generate_crown_design 当前含内冠/可选回切，不等于已实现外冠装配全流程。 |
| FDG | 保留官方 O-Voxel 原生接口；不自行重写 CUDA 网格转换，也不把 FDG 专属逻辑迁到通用几何库。 |

网格空间查询、自交、邻接相交优先 MeshLib。若现有 SindrePy 接口不足，应优先在 SindrePy 补充可复用算法和测试，而非在 ToothForge3D 重复实现；保留 Vedo 渲染及 PyTorch 可微 loss，不能用非可微 MeshLib 代替反向传播。

### 5. 实施与阶段验收

1. P0：修复导入路径、非标准 torch.flatnonzero、数据/模型配置一致性、局部坐标往返偏移；恢复接口契约测试。
2. P0：SindrePy 无标签牙弓坐标算法及完整、半颌、残缺、任意绕 Z 旋转的几何验证；统一训练/推理构造条件，避免 GT 方向泄漏。
3. P1：用单病例对比原始开放冠与原生 FDG 解码冠；统计表面距离、双向颈缘距离、拓扑、尺寸和偏移范围；比较 128/256 分辨率及真实网格空间利用率。
4. P1：单病例过拟合、自主推理及真实渲染；再扩展到第一磨牙小样本，验证 MD/BL/H 独立控制、缺失标签和模态鲁棒性。不得只看 loss。
5. P1：独立病例端到端生成并通过 SindrePy 内外冠装配，检查自交、颈缘、邻接/咬合、壁厚及就位路径；区分 preview 与 validated 结果，实际阅图并报告成功率。
6. P2：RTX 4090 测量数据加载、GPU 利用率、峰值显存及推理耗时；先定位瓶颈，再决定局部注意力、查询采样或 CUDA 加速。固定 SindrePy、O-Voxel、模型及数据库版本，变更坐标规范后重建缓存和训练库。

## 一次性数据预处理

原始训练病例应具有 `current_mesh`、`design_mesh`、目标 FDI 和真实颈缘线（可从开放冠提取）。`opposite_mesh`、邻牙标签以及 `local_frame` 可选；显式 `local_frame` 必须仅由输入扫描/预备体确定。允许原始开放冠；已封底的冠尝试用 SindrePy MeshLib 沿颈缘线裁剪后再转换。对冠体异常、边界太远、FDG 重复/越界坐标直接报错。**当前分支不再使用设计冠估计局部轴。** 仅接受扫描估计或外部明确提供的局部坐标；自动拟合无法确定方向时拒绝输入。

```python
from sindre.ai.vision2d.dinov3_utils import DINOv3Encoder
from src.utils import CrownFDG, FDGConfig
from process import FDGPreprocessor

preprocessor = FDGPreprocessor(CrownFDG(FDGConfig(resolution=128)))

with DINOv3Encoder() as dino:
    report = preprocessor.build_database(
        "data/raw_cases.db",
        "data/toothforge_fdg_v2.db",
        image_encoder=dino,
        augment_variants=4,
        augment_scale=0.10,
        collision_check=True,  # 默认校验邻接牙/对颌表面相交
        max_cases=5,  # 首次先检查截图，确认后改为 None
    )

print(report)
```

若需要查看边界和颈缘线可提前设置 `import importlib; importlib.import_module('process.process').DEBUG = True`，生成 Vedo 离屏截图。此过程可慢一点，**训练前一次性完成**。O-Voxel 原生 FDG 接口由上游实现，不在本项目重新写 CUDA 网格提取。

新库使用 `schema_version=toothforge3d_fdg_v3` 和 `coordinate_frame=scan_arch_margin_v3`，保存 `source_groups` 元数据。同一个原始病例的尺寸增强副本全部位于同一训练集或验证集，避免验证泄漏。


## LMDB 数据库结构与读取

本项目读写两类 SindrePy LMDB：**原始病例库**是预处理输入，保存扫描和病例标注；**FDG 训练库**是 FDGPreprocessor.build_database 的输出，保存训练条件、设计冠监督和 O-Voxel 标签。两者都不是 SQLite 文件，使用 sindre.lmdb.Reader 按样本序号读取，不要用 sqlite3 或直接反序列化文件。

### 打开原始病例库

~~~python
from sindre.lmdb import Reader

with Reader("data/raw_cases.db") as reader:
    print("病例数:", len(reader))
    print("schema_version:", reader.get_meta("schema_version"))
    case = reader[0]  # 有效序号为 0 到 len(reader)-1
    print("顶层键:", sorted(case.keys()))
    print("current_mesh 键:", sorted(case["current_mesh"].keys()))
~~~

原始库的 metadata 由上游数据生成器决定，schema_version 可能缺失；先用 get_meta 检查，不要假定所有来源都有相同 metadata。当前全牙样本的顶层字段包括 order_name、is_upper、current_mesh、opposite_mesh、design_mesh；order_name 是来源病例/订单标识，分享前必须先确认已去标识。病例记录的主要字段如下：

| 键 | 内容与用途 |
| --- | --- |
| current_mesh | 必需。当前牙颌扫描字典；含 vertices [V,3]、faces [F,3] 和可选逐顶点 vertex_labels [V]（缺失使用未知牙位编码 17）。顶点是毫米世界坐标；fdi 可选，存在时作为标签索引到 FDI 值的映射表。标签用于区分牙位、背景和预备体。 |
| opposite_mesh | 可选的对颌扫描字典，至少含 vertices、faces。用于三视图背景、可视化和增强碰撞检查；不是模型的同颌点云输入。 |
| design_mesh | 训练预处理必需，含设计冠 vertices、faces、fdi；只作为目标几何和监督。可含 margin_line、size_mm。推理时不得把此字段作为条件输入。 |
| target_fdi | 可选目标牙 FDI。提取脚本优先读它；缺失时读取 design_mesh.fdi。推理时应显式提供目标牙位。 |
| margin_line | 真实颈缘线 [M,3]，毫米世界坐标，优先级高于 design_mesh.margin_line。缺失时训练流程只会在设计 Mesh 恰有一个有效开放边界环时尝试提取。 |
| local_frame | 可选 [3,3] 右手正交坐标基，列依次为近远中、颊舌、冠向，且由输入扫描/预备体确定。训练与推理均可省略，由扫描估计；失败时显式提供。 |
| size_mm | 可选 [MD, BL, H] 毫米尺寸。训练时优先使用它，否则可由设计冠测量；推理时只有用户明确指定尺寸才填写。 |
| view_features | 可选预计算三视图特征 [3,T,C]。若缺失，预处理/推理需提供 DINOv3 encoder 计算。改变牙位、颈缘线或坐标系后，旧缓存不可复用。 |
| order_name、is_upper | 来源库可带有的订单标识及上颌标记；不是网络输入。order_name 可能含可识别信息。 |
| design_info、score | 来源库可能附带的设计说明或评分；当前训练/推理条件构建不读取它们。 |

Mesh 的 vertices、颈缘线和矩阵原点必须处于一致的毫米世界坐标系；faces 是从 0 开始的三角面顶点索引。读取原始训练库时，设计冠是标签，不能作为推理条件。

### 原始库筛选器写入的 metadata

process.extract_simple.extract_simple 输出每个 FDI 最多前 5 例的子库，并尽量复制源 schema_version。它还写入 samples_per_tooth、tooth_counts、source_count 和 filtered_count。process.extract_6.extract_6 输出 FDI 16/26/36/46 子库，写入 filter_fdi、source_count 和 filtered_count，也会复制源 schema（若有）。这两个输出仍是**原始病例库**，可继续交给预处理；不是 FDG 训练库。

### FDG 训练库 metadata 和样本键

训练库顶层 metadata 由预处理器写入：

| metadata 键 | 作用 |
| --- | --- |
| schema_version | 固定为 toothforge3d_fdg_v3，供读取端识别库类型和版本。 |
| build_complete | 写入开始为 false，完整结束后为 true；训练读取端拒绝不完整的库。 |
| coordinate_frame | 固定为 scan_arch_margin_v3；FDG 网格尺度由颈缘线确定，不依赖目标尺寸。旧版 margin_size_v1 / margin_only_v2 不能直接用于当前训练。 |
| fdg_config | FDGConfig 的分辨率及 O-Voxel 网格参数。 |
| augmentation | 配对尺寸增强设置、碰撞筛选开关和后端说明；碰撞检测不代表测得实体穿透深度。 |
| written | 成功写入的样本条数。 |
| source_groups | 与样本索引逐项对应的原始病例组号；同一病例的尺寸变体必须落入同一训练/验证分区。 |

每条 FDG 样本的主要键：

| 键 | 内容与用途 |
| --- | --- |
| jaw、target_position | 上/下颌类别及 SindrePy 的目标牙位索引（1–16）。 |
| margin_line、size | 局部坐标下的颈缘线，以及监督尺寸 [MD, BL, H] 毫米。增强样本的尺寸对应增强后的冠体。 |
| jaw_points、jaw_labels、jaw_present | 同颌 PTv3 点云、逐点牙位标签（0 为背景、1–16 为牙位）及是否存在有效点云。 |
| view_features | 预计算 DINOv3 三视图特征，形状为 [3,T,C]。 |
| target_vertices、target_faces | 局部毫米坐标下的开放目标冠 Mesh，供监督、几何验证和尺寸测量；属于 GT，不可作为推理输入。 |
| fdg_coords | O-Voxel 活跃体素坐标 [N,3]，每个轴范围为 [0, fdg_resolution)。 |
| fdg_dual_offsets | 与活跃体素一一对应的双顶点偏移 [N,3]。 |
| fdg_intersected | 与活跃体素一一对应的交线标签 [N,3]。 |
| fdg_resolution | FDG 网格边长；必须与训练配置一致。 |
| fdg_center_mm、fdg_scale_mm、fdg_margin_line_mm | FDG 网格与毫米坐标之间的中心、尺度和颈缘线恢复信息。 |
| source_group、variant_index | 原病例组号和配对变体序号；variant_index=0 是原始设计冠，其余为尺寸增强冠。 |
| origin_world、local_frame、world_to_local_transform、frame_source | 可选坐标回写信息：局部原点、局部轴、世界到局部变换及坐标轴来源。 |
| source_fdi | 可选源病例牙位记录。 |

样本记录中不保存原始 raw_order；原始病例分组由 source_group 和 metadata 的 source_groups 表示。训练入口 FDGDataset 会检查版本、完成标记、坐标规范、分辨率以及必须的键；推理入口只接受原始病例库或无 GT 的病例 JSON，明确拒绝此训练标签库。

也可用同一个 Reader 检查 FDG 库：

~~~python
from sindre.lmdb import Reader

with Reader("data/toothforge_fdg_v2.db") as reader:
    print("样本数:", len(reader))
    for key in (
        "schema_version", "build_complete", "coordinate_frame",
        "fdg_config", "augmentation", "written", "source_groups",
    ):
        print(key, reader.get_meta(key))
    sample = reader[0]
    print("样本键:", sorted(sample.keys()))
~~~

**真实长宽高来源要明确**：训练集可以使用已完成设计冠的 MD/BL/H 作为**监督标签**，但不能把它们当作所有样本的必备模型输入。训练默认 65% 的病例隐藏输入尺寸，独立的尺寸回归头始终接受目标尺寸监督；推理默认不需要用户填写，只有明确指定尺寸时才使用用户条件。

## 训练

```python
from src.train import train, FDGTrainingConfig
from src.model import LightFDGConfig
from src.losses import FDGLossConfig

result = train(
    "data/toothforge_fdg_v2.db",
    config=FDGTrainingConfig(
        epochs=100,
        batch_size=2,
        margin_every=16,    # 调用 O-Voxel CUDA 边界 Loss 的间隔
        size_dropout=0.65,  # 训练时65%的病例隐藏目标尺寸输入
        profile_steps=20,   # 分析性能后改为 0
    ),
    model_config=LightFDGConfig(
        resolution=128,
        coarse_resolution=32,
        hidden_dim=128,
    ),
    loss_config=FDGLossConfig(
        coarse_weight=1.0,
        fine_weight=1.0,
        offset_weight=0.5,
        intersection_weight=0.5,
        margin_weight=0.2,
    ),
)
print(result)
```

损失只放在 `src/losses.py`，并在 FP32 计算：`L = 1.0 L_coarse + 1.0 L_fine + 0.5 L_offset + 0.5 L_intersection + 0.2 L_margin + 0.2 L_size + 0.4 L_size_prior`。其中 `L_size` 对从 O-Voxel 解码的真实 Mesh 测量 MD/BL/H，沿颈缘线局部坐标直接监督输出几何，而不仅是尺寸 Embedding。类别不平衡通过有限正例权重和 Dice 稳定处理；Margin Loss 允许约 0.15mm 柔性容差。**不使用视图 Loss**，三视图只在输入预处理时编码。

训练 tqdm 显示 coarse/fine/offset/召回率及间隔性实际尺寸误差（mm）。训练采用 AdamW、BF16、梯度累积/裁剪、SindrePy best/last checkpoint 和可选 torch.profiler。CPU 数学测试可以使用 `margin_every=0`，但完整 FDG 网格训练与推理依赖官方 O-Voxel CUDA 环境。

## 推理

`src/infer.py` 接收**真实牙颌病例路径**和最佳权重，病例不能依赖目标设计冠 Mesh。要求输入：

- `target_fdi`：修复目标牙位；
- `margin_line`：输入扫描坐标下的真实颈缘线（毫米）；
- `size_mm=(MD,BL,H)`：**可选**，用户指定的冠体长宽高（毫米）；不指定则由模型自动估计；
- `local_frame`：可选，近远中、颊舌、冠向构成的 3×3 右手正交矩阵；
- `checkpoint_path`：训练生成的 best.pt 或 last.pt。

必要条件既可保存在病例 JSON 中，也可通过函数传参覆盖。病例没有缓存的三视图特征时，由 SindrePy DINOv3 在推理准备阶段计算。**真正推理不读取目标冠坐标或 FDG 监督**。

```python
import numpy as np
from src.infer import infer

result = infer(
    path="data/case.json",
    checkpoint_path="checkpoints/toothforge_fdg/best.pt",
    target_fdi=36,
    margin_line=np.asarray(margin_points_world, dtype=np.float32),
    # size_mm=(10.5, 9.1, 7.2),  # 可选：仅用户有明确目标时指定
    local_frame=np.asarray(local_axes, dtype=np.float32),
    output_path="output/crown_36.stl",
    refine_margin=True,
    show=True,            # Vedo 交互窗口
    show_context=True,    # 半透明同颌扫描
    show_opposite=True,   # 半透明对颌扫描
)

print(result["vertices"].shape, result["faces"].shape)
print("模型预估尺寸 (mm):", result["estimated_size_mm"])
print("生成冠实测尺寸 (mm):", result["generated_size_mm"])
```

生成 Mesh 默认校验单一开放边界环、连通性、自交、颈缘误差和邻牙/对颌碰撞。未通过则明确报错；只有调试时才显式传入 `validate_geometry=False`，结果将标记 `geometry_quality.verified=False`。通过验证的 Mesh 会从局部 FDG 坐标还原到**原始扫描世界毫米坐标**。`show=True` 将以 Vedo 打开交互窗口：蓝色生成冠、半透明灰色同颌与对颌、红色闭合颈缘线，支持旋转缩放；窗口关闭后函数返回。也可以直接调用 `infer.show_mesh(vertices, faces, case_data=...)`。如预测空体素、CUDA 解码失败或几何边界不符合约束，将明确报错；不会伪造成功的牙冠。

## 可选 MD/BL/H：训练和推理如何一致？

用户通常并不知道牙冠最终长度、宽度和高度。因此，尺寸是**模型可以估计、用户可以覆盖**的控制条件，而不是完成推理的前置条件。

1. **没有尺寸时**：仅根据 FDI、颈缘线、同颌邻牙和三视图的条件编码预测 `estimated_size_mm`，再以它作为形状条件生成冠体。
2. **有尺寸时**：使用 `size_mm=(MD,BL,H)` 覆盖形状条件；尺寸预测头仍可输出参考估计，但不会覆盖用户明确输入。
3. **生成完成后**：从 FDG Mesh 的局部 MD/BL 全宽与颈缘原点至冠顶高度直接测量 `generated_size_mm`。它才是最终实际尺寸，不等于先验估计或用户输入。
4. **训练策略**：始终保存设计冠真实尺寸作为监督标签；通过 `size_dropout=0.65` 随机遮住长宽高输入，独立 `size_prior` SmoothL1 在无已知尺寸时学习恢复尺寸。验证集默认隐藏尺寸，检查自动生成能力。
5. **坐标空间**：v2 FDG 统一用真实颈缘线确定空间尺度；模型预估尺寸与用户条件不会改变 FDG 网格本身。这解决了旧版训练依赖 GT 尺寸确定网格、无尺寸推理时网格不一致的问题。

**升级注意**：新坐标分支要求 SindrePy DentalArchFrame（SindrePy PR #73），v2 数据库与权重亦不兼容。`toothforge3d_fdg_v1 / margin_size_v1` 训练库与权重不得直接作为 v2 使用，必须重新预处理、重新训练并验证原生 O-Voxel CUDA 解码。自动估计只提供初值，最终邻接/咬合质量仍需检查；当前不宣称已实现临床级自动定尺寸。

## 视图缺失与订单分组

预处理保存 view_mask [3] 和 view_scale_mm [3]（正交相机完整纵向视场，毫米）。缺少对颌时仅编码咬合图，侧视图标为缺失；模型显式屏蔽其内容，训练模拟模态缺失。此类推理仅预览，不代表咬合验收。无邻牙标签使用 17，不当作背景 0。订单标识存在时以 SHA-256 分组，同订单牙位及增强变体不能跨训练/验证；显式验证库检查相同订单标识，缺少订单标识仅按源行分组。

## 自主生成验证

GPU 训练默认每轮对最多 4 个原始验证病例独立调用 model.predict，只提供输入条件并隐藏 GT 尺寸；预测完毕后统计 FDG IoU、通过开放冠拓扑与颈缘误差门槛的比例、成功解码病例的平均双向最大颈缘误差。generation_val_cases=0 可关闭。该指标不是临床成功率，最终 CAD 装配和真实阅图仍须单独验证。监督 val_loss 仍用于原 best.pt；不得以监督 loss 代替自主生成指标。

批量推理可复用 CrownInference(checkpoint_path, device='cuda').infer(...)，首次病例加载权重，之后不再重复加载。预处理使用 FDGPreprocessor(converter).build_database(..., strict=False) 可跳过明确的数据 ValueError；其他系统/数据库异常必须中止。

## 验证与部署限制

```powershell
uv lock
uv sync
uv run pytest -q
```

SindrePy 私有依赖、Vedo、O-Voxel 的 CPU/CUDA 原生扩展和 DINOv3 权重需要按照其各自项目方式在开发机安装。GPU 性能优化先使用 Profiler 识别瓶颈，必要时再编译专用 CUDA 算子，不为不明确的瓶颈重复造轮子。

当前代码已增加结构、尺寸敏感性、颈缘固定增强、同病例分组验证、无目标 Mesh 推理、世界坐标回写等测试；**尚未在真实病例、RTX 4090 和 O-Voxel CUDA 环境中执行完整端到端回归**。


## 本地 CUDA wheel 复用（WSL2）

自托管 Runner 在项目的 `wheels/` 目录持久化已构建 wheel，按 Python、PyTorch、CUDA、C++ ABI、平台和 GPU 架构隔离，再按扩展及源码版本分目录。每个目录保存 wheel、SHA256SUMS 和 source-version.txt；构建源码及中间文件继续保留在 `~/.cache/toothforge3d-wheels/`。项目目录中的已校验 wheel 优先用于恢复构建缓存，无需重新编译。NVDiffRast 仅本机保留，不随 GitHub Artifact 上传；其他三个扩展仍通过 Actions Artifact 提供下载。

当前构建针对 Linux x86_64、Python 3.12、PyTorch 2.7.1+cu128、CUDA 12.8、SM 8.9。先确认本机环境匹配，然后在项目根目录执行（选择匹配的 wheelhouse，下面示例仅适用于当前唯一的一套环境）：

```bash
find wheels -name '*.whl'
# 如使用 uv 管理现有虚拟环境，直接安装已构建 wheel，不替换 PyTorch。
uv pip install --python .venv/bin/python --no-deps wheels/cp312-torch2.7.1-cu12-8-abi*-x86_64-sm89/*/*.whl
```

`wheels/` 不纳入 Git 普通提交；本地 wheel 不会被 Actions checkout 清理。当前 wheel 已通过模块导入测试，FDG 原生编解码及梯度测试仍需通过后才能认为完整运行链路可用。


## 分阶段验收门禁

1. 数据处理：真实 LMDB 字段、扫描坐标、颈缘及三视图、128³ FDG 标签、原始开放冠几何质量、固定颈缘尺寸增强、数据读取。全量 140 条原始病例及所有写入的增强记录逐条检查。双向表面采样 P95、双向采样最大误差、真实颈缘到解码表面最大距离均不超过 0.5 mm（初筛阈值，不是临床精度承诺）。原生解码非流形/自交/多开口单独统计，不再作为数据阶段强制门禁；原始训练目标仍必须合法。采样最大值不等同于精确 Hausdorff；颈缘到表面距离不等同于修复后双向边界贴合。增强必须实际产生合格样本。
2. 模型处理：数据阶段通过后验证完整条件输入、尺寸敏感性、无标签及缺失视图、粗细体素输出和资源消耗。
3. 损失处理：模型阶段通过后逐项验证梯度、边界连续性、尺寸及分类监督、有限值和 BF16/FP32 稳定性；不能因原生非流形解码直接中断训练。
4. 训练：前三阶段通过后开展单例过拟合、小样本、多病例训练、自主生成及真实阅图。不同订单分组严格隔离。
5. 推理交付：CuMesh/MeshLib 局部拓扑修复、颈缘保形贴合、单一开放边界、连通性、自交、双向精度与实际美观验收。尚无稳定修复成功率，不把原生解码或未修复结果称为可交付冠。

当前 WSL2 工作流只运行第 1 阶段。真实模型、三维截图和数据库保留本地。训练与推理坐标一致性测试必须使用相同的原始颈缘折线，而不是对 128 点采样结果再次重采样。

### 离线扫描条件增强

使用预备牙（2000+FDI）质心作为球形裁剪中心，缺少标签时使用真实颈缘中心。完整、25–40 mm、15–25 mm、8–15 mm、仅预备牙五类扫描条件重新采样同颌点云、渲染三视图并离线编码；保护预备牙与原始局部坐标。仅预备牙要求可确认的预备牙面片，无标签不伪造。对颌可选，缺失时仍渲染有效颊/舌/咬合三视图；只进入侧视图，不输入 PTv3。训练按 60% 有对颌、40% 无对颌采样（不可用时回退真实可用条件），验证固定原始条件。通过 LMDB 元数据中的独立 NPZ 条件引用共享 FDG，不复制目标增强。在线点云密度、法向噪声、条件 Dropout 保留；颈缘、目标 FDG 和尺寸监督不受扫描扰动影响。尺寸增强碰撞检测始终使用原始真实对颌，缺对颌则跳过尺寸增强。单独预备牙推理若无法恢复牙弓方向，仍需明确局部坐标输入，不能伪造近远中方向。旧数据需重建以获得完整扫描增强条件。

在线点云增强统一复用 `sindre.ai.vision3d.pointcloud_utils.PointCloudAugment`：`RandomInstanceDropout_np`（每例触发概率 0.20，最多删除两颗邻牙，保护背景/未知实例）、`LocalDensityDrop_np`（2 mm 局部稀疏化）、`RandomDropout_np`（最多 50% 丢点）、`Jitter_np`（XYZ 标准差 0.02 mm，截断 3σ；法向微扰后单位化）。在线不再重复执行独立牙弓范围裁剪，实际扫描范围由离线 Mesh 决定。保留点云/视图/牙位/尺寸条件缺失模拟。不对点云单独执行镜像、旋转、缩放、平移或弹性形变，避免破坏与颈缘、DINOv3 和 FDG 的空间一致性。

### 源数据保守修复

无标签牙弓拟合失败时，才使用真实扫描牙位及真实颈缘中心作为锚点，复用 SindrePy DentalArchAlignment（至少两颗实际邻牙，低置信度拒绝），保持冠向 +Z 并由参考牙弓切线确定颊舌轴。此回退依赖扫描标签，不使用设计冠。源冠触发原归一化退化面积阈值时，复用 SindreMesh.clean 保留有效顶点原始坐标，随后仍执行真实颈缘、单边界、连通及自交检查。碰撞环境不可用或尺寸增强 FDG 越界时只拒绝增强，不丢弃已验收的原始目标；报告分别统计原因。未经修复的自交源冠继续拒绝。

## WSL2 主机结果持久化与直接运行

项目目录 `/home/sindre/project/ToothForge3D/outputs/regression/`（Git 忽略）保存每轮真实数据处理的 LMDB、回归报告、网格及截图、日志和运行版本记录。已完成的旧缓存记录自动迁移，旧路径保留符号链接；不覆盖、不删除原始 `datasets/全牙_5.db`。未完成的旧缓存原样保留。

- `runs/<run_id>-<attempt>/`：独立运行目录，失败记录也保留。
- `latest/`：最近完成的一轮（可能未通过）。
- `latest_checked/`：已逐条通过写入记录精度检查的数据子集，**不保证140条全部覆盖**。
- `latest_passed/`：只有全量数据阶段验收通过才出现；未通过不会覆盖该链接。
- `dependencies/<SindrePy SHA>/`：本地已验证依赖源码快照，与现有 `.venv`、`wheels/` 复用。

将最新分支拉到 WSL2 项目目录后，直接执行：

```bash
cd /home/sindre/project/ToothForge3D
.venv/bin/python scripts/wsl2_data.py
````

脚本无需 CLI 参数；默认读取 `datasets/全牙_5.db`，建立新运行目录，不覆盖历史结果。若只需要复用已有已验收的数据库，直接读取 `outputs/regression/latest_passed/fdg_v3_full.db`；若还没有该目录，则说明全量数据验收尚未通过，不自动进入训练。此前在缓存中的部分合格数据可从 `latest_checked/fdg_v3_full.db` 用于研究和数据检查。回归日志和真实病例不上传 GitHub。

### 病例级预处理缓存

主机项目 `outputs/regression/case_cache/<预处理签名>/<病例内容哈希>.npz` 原子保存每个成功病例的 FDG 标签、尺寸增强、点云及全部离线 DINOv3 扫描条件。新回归直接复用命中病例，只计算未命中/失败病例；模型与训练代码更新不影响缓存。缓存签名包含预处理、几何/颈缘算法、相关 SindrePy 源文件、真实 DINOv3 权重、依赖版本和增强参数；变更时建立独立缓存，不混用、不自动删除历史。病例索引参与随机种子及缓存键。当前仍逐条进行几何回归检查（不等于重新计算所有 DINOv3/FDG 训练标签）。碰撞拒绝计数仅统计本轮实际计算；缓存命中数单独报告。

旧版已完成的数据继续保存在 `latest_checked` 或 `latest_passed`，训练可直接读取。首次迁移只尝试恢复已知同版且记录全部通过检查的旧运行，要求原始库和模型权重未在该轮开始后修改；其他旧缓存缺少内容指纹，不自动作为新版本有效数据。强制重新处理：在 Python 中调用 `ResultStore(project).run(refresh_cache=True)`。

缓存专项回归验证：相同输入命中、输入变更失效、NPZ 损坏自动重算、扫描条件和原始标签完整性、原子写入异常保留旧缓存、单病例精准失效。落盘几何验收失败只失效对应病例缓存，不删除已完成历史数据库。缓存命中仍执行独立几何质量检查。

已通过旧缓存的117个病例保留：仅当上一轮全记录几何验收通过、内容键及依赖/权重/参数与指定版本一致时，通过硬链接继承，避免重复生成。新增局部 FDI 配准及源冠保形修复只在原有严格路径失败时尝试；真实邻牙不足两颗或候选方向不一致时仍拒绝。修复候选通过原始拓扑/自交检查、双向表面采样最大0.05 mm与颈缘最大0.25 mm门禁后才能写入。实际修复成功率由下一轮回归确定。

### 阶段 1 有效数据验收与阶段 2

原始数据先确定坐标系、真实颈缘、预备牙保护范围及原始法向，再从同一原始扫描独立派生完整/局部/仅预备牙等增强条件。裁剪不重建坐标系，不修改监督冠；每次使用原始完整几何，避免多次连续裁剪累积信息丢失。尺寸增强基于原始开放冠及完整原始碰撞环境；在线点云噪声只改变观测条件。

用户确认排除全牙_5.db 中已知 11 条不可可靠定向及 1 条自交源冠。128 条有效原始病例、315 条全部几何通过的训练记录、1152 组扫描条件可进入模型验收。以后新增失败不得自动豁免；全量覆盖率单独报告，不能把有效数据通过误称为140/140。阶段2直接复用运行 46137612998-1 的已检查数据，不重新计算离线标签。主机 `outputs/regression/training_ready/fdg_v3_full.db` 只有通过本次有效数据校验后建立；不是临床可交付冠。运行模型验证：`python -m tests.run_model_regression`（使用现有 .venv、固定 SindrePy 快照及 CI 的 TF_PROJECT/TF_DB/TF_RESULTS 环境）。实际网络前向测试 FP32/BF16、尺寸掩码、无邻牙、无标签及真实裁剪条件；损失和反向训练仍属于后续阶段。

### 本机与 RTX 4090 的分工

本机 RTX 4060 只做冒烟验证：实际生产网络结构、128³ FDG/32³ 粗网格不变，batch=1、同颌1024点、细体素查询512个，逐条件执行 FP32/BF16 前向，不启动优化器或正式训练。PyTorch CUDA 缓存分配器上限取6 GiB与初始可用显存70%的较小值（不包含 CUDA 上下文、第三方原生扩展等全部占用）；预算不足1 GiB则停止，报告实际峰值allocated/reserved。后续损失阶段也只做有限步反向和数值检查，完整训练移交 RTX 4090，使用已有训练库/原始缓存，不为了本机显存修改模型架构。4090 的 batch、采样规模和训练显存应在其环境上独立测量，当前不承诺具体上限。

### 第3阶段：低显存真实损失验收

不执行正式训练，不改变128³ FDG或生产网络通道。使用已通过阶段2的原始训练库，batch=1、1024同颌点、512查询；分别检查 FP32/BF16 的结构、偏移、相交、自然尺寸、真实 O-Voxel 网格颈缘及尺寸损失，验证网格损失直接向几何头反传。完整 FDG 查询保持 FP32，颈缘距离精确分块查找，仅保留命中的线段参与反向；不使用近似距离替代。6 GiB PyTorch 分配器限制，正式优化器和训练留待后续。

### 第4阶段：本机训练流程及断点往返验收

真实生产训练器仅使用两个训练记录和一个独立验证记录，每轮 batch=1，合计最多4次优化器更新。先保存第1轮，再用新训练器恢复第2轮（两次总计划均为2轮，避免把余弦学习率提前降为0）。验证独立病例分组、权重实际更新、模型/优化器/学习率状态恢复、checkpoint 重载预测一致性。所有测试权重留在本地回归目录，不作为正式训练权重或可交付模型。关闭未训练模型的自主生成评价；第5阶段独立验证推理链路。

本机回归统一显存上限调整为6 GiB（6144 MiB），实际 PyTorch 缓存分配预算仍取上限与初始可用显存70%的较小值；不含 CUDA 上下文或第三方原生分配，保留本机余量。Batch=1、1024点、512查询不变；不进行正式训练。

### 第5阶段：无 GT 推理与交付安全

扫描输入重新构建条件，使用第4阶段仅四次更新的冒烟权重验证真正无 GT 推理及拒绝机制；逐条检查315条缓存记录的粗细体素容量，另对三个真实参考 FDG 原生解码诊断严格拓扑与颈缘覆盖。参考解码不是生成结果，随机权重不用于临床质量验收。保留6 GiB分配上限，不启动正式训练。

真实315条缓存容量统计：粗体素最大940（旧512上限拒绝34条），细体素最大14905。生产默认上限调整为粗2048、细24576，所有查询按8192块执行；网络结构、训练分辨率和权重不变。阶段4历史权重只在本地复制并更新推理容量配置用于冒烟，不修改原 checkpoint。推理坐标复验使用原始颈缘线和自动扫描坐标，避免重复重采样。

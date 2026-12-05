# 牙冠生成研发原则：AI 生成与几何后处理

更新：2026-12-04

## 1. 核心目标

ToothForge3D 的核心是端到端 AI 生成高质量开放外冠，而不是研究或重新实现通用 FDG 表示。模型负责根据真实扫描、预备体、FDI、颈缘线及可选尺寸条件生成牙冠形态、位置、尺寸和解剖细节；确定性几何算法负责输出网格的合法性及有限修整。后处理不等于模板变形，不得用模板替换生成失败的牙冠。独立 CrownDeformer 项目不作为 AI 推理回退。

## 2. 决策依据

参考 Microsoft TRELLIS.2 / O-Voxel 的生成与网格后处理分工。FDG 支持开放及非流形曲面，原生解码并不保证流形拓扑。允许中间网格存在可修复缺陷，但不降低最终牙科质量要求。

本项目 20 个 canonical 独立验证病例的连接诊断（80 组）：

| 指标（病例均值） | 真实 FDG | AI Best |
| --- | ---: | ---: |
| 活跃体素 | 5646.95 | 11334.70 |
| 非流形边 | 45.50 | 2907.95 |
| 非颈缘边界边 | 37.05 | 4041.45 |
| 表面 P95（mm） | 0.01815 | 1.16332 |

简单删除非法四边形后，AI Best 的非流形边降为 0，但非颈缘边界边增至 4399.95，连通体由 11.7 增至 15.9，P95 增至 1.20326 mm，仍然 0/20 严格拓扑合格。真实 FDG 的低几何误差说明目前表示具备较高形状保真能力，但不证明原始源冠均无缺陷，也不证明所有生成网格都可修复。不能用删除大量有效面片或降低验收标准换取非流形边归零。

证据：[连接诊断 #47270175048](https://github.com/SindreYang/ToothForge3D/actions/runs/47270175048)；[20 轮增强微调 #47230285610](https://github.com/SindreYang/ToothForge3D/actions/runs/47230285610)；[10 轮召回/颈缘微调 #47252910333](https://github.com/SindreYang/ToothForge3D/actions/runs/47252910333)。

## 3. 明确职责

| 环节 | 职责 |
| --- | --- |
| AI 网络 | 牙冠解剖形态、牙尖窝沟、尺寸、位置、表面细节及输入条件响应。优先解决泛化及几何精度。 |
| O-Voxel / FDG | 几何表达、编码、快速解码；继续复用官方实现，不追求原生网格绝对拓扑正确。 |
| CuMesh | 优先研究网格清理、重复面、非流形修复、小碎片处理、绕序与法线统一。 |
| SindrePy / MeshLib | 复用必要的重建、颈缘裁剪、有限边界贴合与几何质量检查。 |
| 最终验收 | 几何精度、单一开放颈缘环、连通性、非流形、自交、尺寸、牙科适用性。内冠、厚度、就位道及咬合按实际 CAD 条件另行验收。 |

目标流程：

真实输入条件 → AI 生成 FDG → 原生解码网格 → 保护颈缘的 CuMesh 后处理 → 必要时 SindrePy / MeshLib 重建和裁剪 → 开放外冠验收及导出。

## 4. 当前研发取舍

- 优先引入 CuMesh 后处理，独立验证后再接入正式推理。
- 不新增可学习四边形拆分权重（TRELLIS.2 的第七个几何输出通道）；继续使用官方默认拆分规则。改变对角线不解决四边形之间的非法连接。
- 暂缓 FDG 真值拓扑优化及严格拓扑监督专项，不自行重写 O-Voxel 编解码。现有诊断结果作为研究记录保留。
- 暂不继续反复调节 Fine/Intersection 的 BCE 或 Tversky 权重，不以延长到 200 轮代替有效验证。
- 保留原始 500 轮及各阶段微调 Best/Last 权重，复用现有缓存；新实验独立保存，不覆盖历史成果。维持现有网络结构，避免为非核心功能破坏权重兼容性。
- 保留具有几何价值的 Normal、Edge 监督；统一面朝向和法线计算由后处理负责。
- 后续优先研究可微深度、轮廓、法线渲染监督，先小规模对照验证真实形态改善，再扩大训练。不照搬 TRELLIS.2 大规模模型架构。
- 分辨率、网格重建方案等按实际精度/性能/显存收益评估，不默认提高分辨率。

## 5. 后处理实施与验收约束

1. 保留 AI 原始解码结果；每个阶段独立保存输出和指标。对照真实设计冠只用于离线评价，正式推理不能使用 GT。
2. 首先评估 CuMesh 清理、非流形修复、碎片处理、法线方向等单项及组合效果。禁止无条件补洞而封闭颈缘线；碎片删除不能破坏牙尖及有效冠面。
3. 简单清理不足时，评估 SindrePy / MeshLib 局部或整体重建，并结合真实输入颈缘线恢复开放边界；记录几何位移、重建误差及耗时。无法可靠修复则明确报告失败，保留原始预览，不以模板代替、不标为合格。
4. 同一批独立病例比较原始网格与各阶段结果：双向表面 P95、最大采样误差、颈缘到边界及边界到颈缘距离、非颈缘孔洞、连通性、非流形边、自交及法线一致性，同时检查真实形态、尺寸和耗时。非流形边归零不等于拓扑合格；必须保留唯一开放颈缘边界，确保没有新增明显几何缺陷。
5. 渲染监督实验应使用统一坐标、相机和物理尺度；区分真实拓扑上的辅助监督与自主生成网格的验证。继续从已有最优权重微调，验证集改善后才扩大训练规模。

## 6. 参考实现与状态

- [Microsoft TRELLIS.2](https://github.com/microsoft/TRELLIS.2)
- [Shape VAE 训练监督](https://github.com/microsoft/TRELLIS.2/blob/main/trellis2/trainers/vae/shape_vae.py)
- [FDG VAE 解码器](https://github.com/microsoft/TRELLIS.2/blob/main/trellis2/models/sc_vaes/fdg_vae.py)
- [O-Voxel 后处理](https://github.com/microsoft/TRELLIS.2/blob/main/o-voxel/o_voxel/postprocess.py)
- [独立 CrownDeformer](crown_deform.md)

本文为当前研发决策与实施约束，不代表 CuMesh 后处理、MeshLib 重建、渲染监督已在正式推理中实现或通过验收。已有实验和历史文档保留；涉及后续 FDG 专项、模型修改和验收策略的决策以本文为准。

## 7. 实验导出规范

2026-12-04：实验网格及输入点云统一保存 PLY，不重复导出 STL。保留训练权重、指标 JSON、日志及必要的内部缓存。统一复用 `write_mesh`；保留既有病例目录与各阶段文件名。已经运行的固定提交继续使用其原始导出逻辑，不中断任务，不删除历史文件。后续独立监测工作流应使用包含此导出规范的训练代码版本。

## Encoder-only + Wide MLP 微调

保留原始轻量 PTv3 三阶段 32/64/96 编码器，去掉学习式 decoder；通过 pooling inverse 映射各层特征到原输入顺序，并用 192→32 投影适配现有 MCDG。基础 MLP 改为 161→1024→512→256→128→7；通过 SiLU 正负成对传递原始 logits 初始化旧函数，原有偏移/分类残差保留。PTv3 decoder 移除会改变条件特征，整个模型并非完全等价。继承 stage3 Best，128³、3640 个增强训练条件、双向表面距离监督（固定 GT 连接）不变，100 epoch；新 MLP 和融合投影 3e-4，其余 1e-5。训练 checkpoint 单独保存在 outputs/training/molar6_encoder_wide_v1，网格仅 PLY。加载新版权重前先构建 WideFDGModel 并调用 upgrade_wide_fdg，再 strict load。


## Encoder-only 多尺度容量 V2（独立实验）

保持 Encoder-only 三阶段及精确 pooling inverse 对齐，不重新加入学习式 decoder。编码通道从 32/64/96 增至 64/128/256；拼接 448 通道，经两层投影输出逐点 256 维特征；MCDG 全局宽度 512，8 头注意力，同颌聚合 64 tokens。为隔离容量变量，编码深度保持 (1,1,1)，粗网格 32³、24 通道与细网格 128³ 保持不变；Wide MLP 隐层保持 1024/512/256/128，输入从 161 增至 545，输出仍为 7。保留原 Fourier、offset、intersection 残差头和 Loss。局部 token 尚未直接注入 FDG query，独立空间注意力实验另行评估。

V2 不是函数等价的旧权重扩展：先严格检查 Stage 3 checkpoint，再仅迁移形状一致的 grid_stem/backbone/coarse_head；其余新参数重新初始化。旧空间主干学习率 1e-5，新参数 3e-4，新的优化器与独立 checkpoint 目录 molar6_encoder_wide_v2。V1 默认入口、权重与历史输出不改。设置 TF_ENCODER_VARIANT=v2、TF_ENCODER_MANIFEST、TF_ENCODER_SOURCE、TF_PROJECT、TF_DB、TF_RESULTS 可选择新实验；TF_ENCODER_SMOKE=1 仅执行真实训练一步、不覆盖权重。默认完整实验 100 epoch，可显式设置 TF_ENCODER_EPOCHS。L40S 独立验收优先，避免与已有训练争抢 GPU；不得据代码提交宣称精度或训练已通过。


## V3：三维 U-Net 与多尺度条件交叉桥接（独立实验）

V3 保留 V2 的 PTv3 encoder-only 三尺度编码（64/128/256、448→256）及 MCDG 512 维全局特征、64 个同颌 tokens。将原浅层 24 通道 3D CNN 替换为四级稠密 3D U-Net：32³×64 → 16³×128 → 8³×256 → 4³×384，再逐级上采样，分别与对应尺度 encoder 特征拼接、卷积融合并残差细化。32³、16³、8³ 均有同尺度 skip bridge；4³ 瓶颈、8³ 和 16³ decoder 增加空间 query 对 MCDG 有效条件 tokens 的 8 头 cross attention，带空间位置编码、mask、残差 FFN。保留全局 FiLM；缺失视图 tokens 不参与交叉注意力。局部条件不再只经 global pooling 注入空间主干。

输出保持 32³×64 粗空间特征、128³ fine FDG 及 7 个输出（fine、dual offsets、intersection）。Wide MLP 为 585→1024→512→256→128→7，保留 Fourier、offset、classification 残差分支及既有 surface/FDG loss；原生 O-Voxel 几何解码接口不变。32³ 主干采用稠密卷积，128³ 继续按查询点预测，不建立 128³ 稠密特征张量。

V3 通过 TF_ENCODER_VARIANT=v3 选择，独立目录 molar6_encoder_wide_v3。因为主干、FiLM 与输入通道均变更，V3 从新权重初始化，不把 Stage 3 或 V2 权重强制裁剪或填充；当前训练脚本仍要求 Stage 3 best 通过数据契约与原结构 strict load 检查，但不迁移其参数。全网学习率 3e-4。V1/V2 与原有 checkpoint 保留。先运行 L40S 独立 smoke：形状、有限 loss/梯度、每尺度点云融合梯度、三个 cross-attention 桥接梯度、skip 两路梯度、无效 token 屏蔽和有效 token 响应；有完整修复数据时再执行真实病例的一步训练。尚未完成实测前不宣称形态提升，也不自动启动长周期训练。


## V4 候选：直接复用 TRELLIS.2 官方 Shape SC-VAE

按最新决策，优先验证官方 FlexiDualGridVaeDecoder，而不是自行实现稀疏解码器。采用微软官方 shape_enc_next_dc_f16c32_fp16 与 shape_dec_next_dc_f16c32_fp16，32 维 raw sparse latent、16 倍空间倍率；固定源码 75fbf0183001ed9876c8dbb35de6b68552ee08bd 和权重 revision 8dd6d2f7837c6dc815b319d07f200418b99b1572，严格加载 safetensors。只使用形状模型，不下载 4B 完整生成 pipeline、纹理、Flow Transformer 权重。使用 src/trellis_shape_vae.py；解码独立重建 sparse tensor，不携带 GT subdivision cache，不执行模板回退、补洞、裁剪或贴线来掩盖原生误差。

第一阶段：tests/audit_trellis_shape_vae.py 对修复后映射验证过的20个独立保留病例（每个 FDI 5 个）使用原始病例坐标，分别在128³、256³做原生 FDG 与 VAE 重建对比。记录表面 P95、采样最大值、双向颈缘距离、严格开放拓扑、耗时、显存及 latent token 数；输出本机 PLY、NPZ 和 JSON。研究初筛 P95<=0.15 mm、颈缘至表面最大距离<=0.3 mm、双向采样边界 P95<=0.3 mm；拓扑单独统计，不是临床验收。该实验不是 AI 条件生成，不使用验证病例更新权重。缺失依赖或重建失败应明确报告，不能换成自制 decoder。V1/V2/V3 和在途任务保留。

后续架构（待重建证据确认）：PTv3/MCDG 条件 tokens → Conditional Transformer 预测稀疏坐标及每坐标32维 raw shape latent → 官方冻结 Shape VAE Decoder → O-Voxel Mesh。条件预测不得读取设计冠 latent 坐标作为推理输入；训练监督使用原始200个训练病例的离线 latent，保留20个独立验证病例。是否微调官方解码器、是否采用256³以及是否增加稀疏结构预测阶段，根据重建及条件预测效果决定。此提交仅接入官方 VAE 与验证流程，尚未实现条件 latent 生成训练，不得称为完整 V4。


### V4 FDI 强条件与专用模型开关

通用模型默认启用 FDICondition：32 个恒牙独立牙位 embedding（不混用上下颌同颌索引）与颌位、象限、牙序、牙型分层 embedding 拼接融合成 512D，并保留独立精确牙位残差。FDI token 同时参与 MCDG 尺寸预测、全局融合与有效条件 tokens。新增 FDIBlockModulation，用于后续 Transformer 每个 block 的独立残差调制；尚未连接尚待实现的 latent predictor。官方 Shape VAE Decoder 保持原始权重和接口，不修改其 latent 维度或引入 FDI 参数。

build_shape_condition_encoder(image_dim=..., dedicated_fdis=None) 默认通用模式；dedicated_fdis=(16,) 等表示专用模型，关闭显式 FDI token、全局直接牙位注入及后续 block 调制；仍校验输入牙位、保留真实颈缘线、点云、尺寸、邻牙标签和相对牙位信息。允许显式选择 (16,26,36,46) 作第一磨牙专用对照，但上下颌形态不同，不能默认认定四个牙位可互换。FDI scope 与 width 保存于 checkpoint extra state，加载时不允许模式或范围不一致。历史 V1/V2/V3 默认 MCDG 行为不变。测试覆盖32个牙位映射、分层 embedding 梯度、专用范围拒绝、显式关闭时严格旁路、MCDG token mask 与几何条件一致性。新模块不代表完整条件生成器已经实现；须实测后再训练。


### V4 最新约束：开放冠、仅固定 Z 轴、混合精度

用户确认：开放冠不增加实体内外 OCC（Solid Occupancy）监督，不强制水密化，也不额外增加独立表面 OCC 监督。仅预测官方 Shape VAE Encoder 输出的有效稀疏 latent 坐标与 32 维特征；有效坐标分类是稀疏结构预测，不代表实体内外。水密参考仅为独立辅助实验，不阻塞开放冠训练，不以修补结果替换原始监督。

新数据坐标规范仅固定 Z=normalize(预备体中心-颈缘线中心)，以闭合颈缘弧长加权中心为原点。不使用设计冠、邻牙解剖方向或 PCA 固定 X/Y；构造任意合法右手正交基，训练按确定性随机种子绕 Z 轴增强，训练监督、颈缘、点云及法线统一变换。推理保存正逆变换；坐标和 Latent 缓存必须按新版本重新生成，不能复用旧平面法向 canonical 缓存，也不能直接旋转旧稀疏 latent 代替重新编码。固定 Z 方向依赖完整可用预备体中心，退化或缺失时明确报错，不用 GT 补齐。以上为新版本约束，旧任务和旧权重不覆盖。

V4 训练默认 BF16 autocast（支持时），FP32 loss、优化器、敏感几何与稀疏算子；官方 Shape VAE 保持原 FP16 配置并与上游 autocast 分隔。记录实际使用的精度、各模块回退、finite loss/grad、峰值 allocated/reserved 及整卡显存。旧专项脚本仍为 FP32；V4 latent predictor、Z-only 缓存生成和 BF16 训练入口尚待实现及实测。

数据状态（2026-12-04）：修复后原始 LMDB 220/220 身份匹配，200 train/20 holdout；原始增强清单 4005 条（3640/365），不等于已生成新训练缓存。L40S run 47357212173 因 GPU 忙而超时，canonical/增强缓存及正式训练未完成；独立 MeshFix 133/220 合格，retry run 47358513806 仍有 87 条失败（退化面），不阻塞新开放冠路线。官方 VAE 重建 run 47363217397 尚排队。V4 新坐标及其 latent 缓存尚未生成。


### V4 CPU 数据增强实现

新增 src/z_only_frame.py 与 tests/prepare_v4_z_augmentations.py，使用修复 LMDB、原始/适配 NPZ 身份校验及完整真实预备体中心，仅固定 Z；X/Y 为数值正交基，不代表近远中/颊舌轴。每个原始病例最多四个 roll（训练三个非零角有随机扰动），旋转后的监督冠独立保存，同一 roll 下采样/近裁剪/半侧缺失/上下文随机丢弃/仅预备体/无邻牙标签等条件共享几何目标。颈缘线循环移位，点云 4096×6、至少1024真实预备体点、颈缘128点；不修改原始文件。训练/验证仍按原始病例隔离（3640/365 条条件）。最多880份旋转目标需独立 VAE 编码，不旋转旧 latent。8 CPU workers，不占 GPU，不依赖旧 canonical 缓存或水密修复。输出 outputs/training/v4_z_only_roll4_open_crown_v1/<manifest hash>/inventory.json；不上传真实病例。当前仅提交/调度，等待实际验收。任意 roll 下的局部 X/Y 尺寸不能直接称 MD/BL，显式用户 MD/BL 的方向语义需另行设计；初版关闭显式尺寸输入，不把 GT 尺寸泄漏至条件。


### V4 分辨率上限（用户确认）

最终 FDG 输出每轴最多 256 个体素（256³）；只比较 128³ 与 256³，不引入 512³ 或 1024³。官方 Shape VAE 保持 16 倍空间倍率和 32 通道 raw latent，因此最大 latent 网格为 16³、每个有效坐标 32 维。若容量不足，优先优化条件 token、Transformer 隐层及深度、Latent 监督和稀疏结构预测，不扩大官方 decoder 输入通道，不突破体素上限。现有 128³/256³ 重建实验和 CPU 增强流程保持不变；正式 V4 生成器及训练入口须校验该上限。实际精度仍待重建验收。


### V4 直接 Latent 监督拟合

新增 src/v4_latent.py：16³=4096 个固定三维查询、27维 Fourier 位置特征、512维隐藏层、8个轴向 Self Attention + 条件 Cross Attention + FDI 残差调制 block（8头、FFN 2048），逐位置预测有效稀疏结构和 32 维 latent；不使用真实 latent 坐标作为网络输入。采用轴向注意力（X/Y/Z 轮换）代替4096²全局注意力，三个连续 block 具有跨三轴的信息传播路径。Latent head 512→512→256→128→32，官方 decoder 不变。Loss = 平衡结构 BCE + 0.5 Dice + Smooth L1（beta=.1）+ 0.1 Cosine；只在 GT 有效坐标监督特征，不做实体内外 OCC。Latent 使用训练目标逐通道 mean/std（std 最低 .01），送入官方 decoder 前恢复 raw 值。

先执行 tests/train_v4_latent_fit.py，固定选取一个16号训练病例（不是验证病例），使用新 Z-only 坐标，独立生成一组256³ FDG 和官方 posterior-mean latent；记录原生 FDG、真实 latent 解码 oracle、预测 latent 解码三个几何指标及 PLY。真实 VAE encoder/decoder 冻结且训练循环期间移出 GPU，仅训练条件编码器与 Transformer，300 optimizer steps、AdamW lr=3e-4，BF16 autocast（若支持），PTv3 稀疏算子路径暂保 FP32，Loss/优化器 FP32。单病例研究 gate：support IoU>=.95 且标准化 latent MAE<=.15；几何验收单独记录，不代表泛化。fit.pt 仅为拟合测试权重，不覆盖正式 checkpoint，不作为全数据最佳模型。完整200病例训练仍须通过 CPU 增强、官方重建以及独立 latent 缓存验证，训练统计量只使用训练病例的唯一旋转目标，验证病例不参与梯度更新。CI 已安排，尚未实测收敛或显存。


### V4 对照实验：Latent 监督 vs 直接几何监督

用户调整双卡实验，不再以隐藏宽度256 vs 512作为当前主要对照。A 保留 L40S run 47367927640，512宽、8层、300步、BF16、256³；B 使用独立 experiment/v4-geometry-direct-4090 分支和 RTX 4090，同网络同训练病例及同 seed，取消 Smooth L1 latent 和 cosine latent loss，保留相同稀疏结构 BCE/Dice；冻结官方 Shape VAE Decoder，通过官方稀疏解码器的可微 FDG 输出监督双顶点 offset、intersection logits、四级 subdivision logits，并检查几何梯度能到达预测 latent。训练使用 GT 有效坐标和从 FDG 坐标构建的 teacher routing cache，绝不把 GT latent 特征作为 decoder 输入；两组相同训练病例的 latent mean/std 用于还原尺度，B 中 latent MAE 仅诊断。B 并非仅对最终自由生成 mesh 做端到端 loss：硬拓扑选择不可微，先验证可微几何代理监督，推理/验收必须清空 GT routing 独立解码预测坐标与特征。比较固定步数下自由解码的双向 Surface P95、margin、拓扑、support IoU、latent MAE，显存和耗时分卡记录；跨 GPU 耗时不能作为架构或监督方式的严格因果比较。两组均保留单病例拟合性质，不代表泛化。旧 width256 run 47368331017 已触发，当前 connector 没有取消工作流动作，不再安排新宽度对照；4090 使用相同 UUID 锁避免抢占。新 B 的代码与工作流已提交，尚未验证梯度及显存是否能在24GB上稳定运行。


### Runner 并行调度规范与 V4 执行记录

2026-12-05（北京时间）：用户提供的 Runner 管理页面显示 L40-4090-1、L40-4090-3、L40-4090-4 空闲，L40-4090-2 忙碌，本地 RTX4060 Runner 离线。此前 V4 三项工作均指定 l40s-prepare，导致可用执行槽位未被利用。后续同一双卡数据主机的独立任务应允许通用 self-hosted/Linux/X64 Runner 调度，先检查共享项目目录、修复 DB 路径和 L40S/RTX4090 型号；不满足条件直接失败，不在错误主机训练。Runner 标签仅用于筛选执行环境，不等于 GPU 资源隔离。GPU 任务按具体 GPU UUID 设置 CUDA_VISIBLE_DEVICES，使用同一主机共享 datasets/.gpu-<UUID>.lock 加锁，并检查现有计算进程，不抢占或停止其他训练。CPU 数据准备使用 CUDA_VISIBLE_DEVICES="" 与独立数据锁，最多8个 worker，可与双 GPU 任务并行。不同实验使用独立输出目录及并发组；同一实验的新提交可替换旧排队任务，不取消其他实验或既有正式训练。不得宣称多个 Runner 等于多台独立 GPU 主机。

本次三项工作已替换旧排队任务：A 原 run 47367927640 → [47371401792](https://github.com/SindreYang/ToothForge3D/actions/runs/47371401792)；B 原 run 47368824615 → [47371409830](https://github.com/SindreYang/ToothForge3D/actions/runs/47371409830)；CPU 增强原 run 47365436683 → [47371420352](https://github.com/SindreYang/ToothForge3D/actions/runs/47371420352)。旧三项均已确认取消，新三项均已获 Runner 并进入 in_progress。最新检查 A/B 正在获取固定版本 TRELLIS.2 源码及权重，CPU 已进入数据增强执行步骤；尚无训练 Loss、梯度、显存或完整增强验收结果。官方 VAE 历史重建任务及其他实验不因此取消。以后更新本节须以实际 CI/训练日志为依据，区分 Runner 启动、GPU 训练启动和训练完成。


### 2026-12-05 最新数据验收及 VAE 兼容修复

CPU 增强 run 47371420352 已通过，日志 V4_AUG_SUMMARY {'train': 3640, 'val': 365} targets 880 errors []。4005/4005 条条件、880 个 Z-only 旋转监督目标生成完成，原病例仍按训练/验证隔离；尚不代表全部 VAE latent 已编码。RTX4090 B run 47371409830 在官方模型初始化阶段失败：官方 encoder JSON 含 resolution 元数据，而固定源码的 FlexiDualGridVaeEncoder 构造函数不接收该参数。两分支均修复，仅在 Encoder 端移除 resolution 元数据，Decoder 保留分辨率参数，其余未知参数及权重严格校验；不改变官方权重。B 修复提交 32d06fd，A 修复提交 02a81fe。A 原任务 47371401792 仍处执行阶段，日志暂不可获取；新提交触发修复后的 CI，未确认任何 optimizer step 或 Loss。待实际运行验证兼容修复，不宣称训练成功。


### VAE 官方配置版本修订

RTX4090 run 47372451395 第二次初始化失败，错误为 FlexiDualGridVaeEncoder 不接收 up_block_type；旧固定版本的 encoder JSON 并非正确的构造契约。核对微软 Hugging Face 官方 Encoder 配置及 2025-12-23 修正提交 8f80e86a6862e1965c4b455b039ee2111cd3e096，使用该固定 revision 的 encoder JSON（down_block_type 为 SparseResBlockS2C3d），其余权重和 decoder JSON 保持原 revision，仍 strict load；不继续靠逐项删除未知参数绕过错误。A 提交 8b7d400，B 提交 837f8e3，已触发新一轮 CI，尚未验证实际加载、梯度与训练。4005条增强条件与880个目标已完成，独立 latent 缓存待生成。


### V4 双卡只读监控

新增 `.github/workflows/v4_live_monitor.yml`，使用剩余 Linux Runner，CUDA_VISIBLE_DEVICES=""，每60秒读取 nvidia-smi、两组训练目录的原子 report.json、最近训练指标及错误，不占用训练 GPU、不加训练锁、不修改进程。单次监控60轮，最长65分钟。监控 run [47373441247](https://github.com/SindreYang/ToothForge3D/actions/runs/47373441247) 已进入采集步骤。运行中的 GitHub 日志可能暂不能通过 API 下载，不能据此宣称训练迭代已发生。A run 47372683986 仍处执行阶段；B run 47372675216 已成功加载官方 Encoder/Decoder 并完成真实 latent 解码（surface P95=0.030759 mm，margin-to-surface max=0.076541 mm），但拓扑未通过（240 nonmanifold edges，617 boundary edges），首次反向传播在 flex_gemm sparse submanifold conv backward 中因 NoneType.reshape 失败，未完成优化步骤。后续须针对冻结 Decoder 的输入梯度路径修复并验证，保持 A/B 同架构、同病例和监督定义，不以此宣称拟合成功。


### B 组冻结 Decoder 的 FlexGEMM 反向兼容修复

已对照 FlexGEMM 源码 6dd94a859c26ee8246888502eada3dd8ad85532e 的 submanifold_conv3d.py：隐式 GEMM 四条分支会无条件 reshape grad_weight，而冻结卷积核时该梯度允许为 None；与 run 47372675216 的第312行异常相符。B 分支提交 ccb23a6、85a5ba7，仅在训练进程内对已校验的源码形态增加 None 防护（同时处理无 bias 的情况），不改共享 conda 环境、不解冻官方权重、不改变监督定义。训练前执行真实 CUDA 冻结/非冻结卷积输入梯度一致性检查（FP16、相同输入和权重），必须通过后才进入300步拟合；正式几何梯度仍需通过既有 finite/nonzero gate。此修复尚未实际验收。A 原任务 47372683986 仍执行中，不重启；只读监控 47373441247 继续执行。数据增强完成状态不变。


### V4 双卡完整数据 50 Epoch 对照（效率优先）

用户要求两组均跑50轮并优先效率。使用独立分支 experiment/v4-geometry-direct-4090 上的同一训练入口，不改变512宽、8层、256³分辨率、官方冻结 Decoder 和 A/B 监督定义。B 单例 run 47373839462 已通过冻结 FlexGEMM 梯度验证，完成300步，末次 Loss=1.705307、预测结构 IoU=0.87234、Surface P95=1.95188mm、颈缘最大误差=1.46325mm，峰值 allocated=3450.94MiB；失败为95%结构门禁未通过，非运行崩溃。A 单例任务不被覆盖。

新增 tests/prepare_v4_full50_cache.py、tests/train_v4_full50.py、.github/workflows/v4_full50.yml。首先从已完成的4005条件和880旋转目标一次性准备共享 FDG/Latent 缓存，4 CPU worker 与 GPU Encoder 重叠执行；训练通道统计仅用唯一训练目标，缓存原子落盘且严格检查完整性。共享缓存完成后矩阵任务分别绑定 L40S（Latent loss）及4090（几何 loss），同种子、同顺序、同 batch=4、50 Epoch、每轮910次更新、合计45500次更新/组、Fused AdamW、BF16（PTv3 FP32），余弦学习率3e-4至3e-5。B 批量官方解码并使用真实坐标路由，仍无直接 Latent Loss；A 冻结 Decoder 仅在定期几何验收时放入 GPU。训练数据读入内存、独立日志，每轮原子保存含优化器/调度器/RNG 的断点，重复运行同一提交同一 run 可恢复。365条件每轮验证，20独立原始病例在第1轮和每5轮自由解码，不以 GT routing 验收，完整20例几何结果方可选最佳权重。缓存或训练失败不静默丢弃病例；目前批量版本未验收，显存和吞吐须以实际报告为准。

启动 CI [47378099734](https://github.com/SindreYang/ToothForge3D/actions/runs/47378099734)，先执行共享编码，成功后两 GPU 任务并行；保留 GPU UUID 锁与原训练，不抢占其他进程。监控工作流同步扩展 full50 与缓存读取。训练代码提交 2174201、0f7dda5，CI 95c740a；当前尚未确认共享编码完成或50轮实际训练启动。


### 2026-12-05 02:48 CST 双卡实测及取消记录

共享缓存 run 47378099734 成功：880/880，0错误，训练 token 74491。B 正式训练实际完成38轮及第39轮第1步（34581次更新），第38轮平均 Loss 0.829486、验证 Structure IoU 0.721246、Recall 0.850807、Precision 0.824692、标准化 Latent MAE 0.843252、峰值 allocated 7293.65 MiB、reserved 8140 MiB、每轮训练133.52秒。B 于 UTC 18:15:31 取消；A 正式任务日志持续 GPU_BUSY，UTC 18:25:18 取消，未发现 optimizer step，不能称为已训练。两组均未完成50轮。监控 47378181073 成功结束。B 冻结 decoder 反向兼容修复已通过实际批量训练，不重复修改。取消原因未知；第38轮断点文件实际存在性及几何验收报告仍待只读核实。未停止其他任务，未改变网络或监督方案。


### 2026-12-05 12:09 CST 恢复原50轮实验

用户继续推进。确认 run 47378099734 两训练任务均为 cancelled，cache 成功；监控报告确认 B 已完成38轮并进入39轮第1步、A 无报告。通过 GitHub rerun failed jobs 恢复同一 run、同一固定提交、原输出路径及原缓存，不重复触发训练源码修改。新 A job 145539055538、B job 145539055817 均已进入 queued，cache 仍为 success。B 应按既有 last.pt 恢复模型/优化器/调度器/RNG；尚未核实实际断点文件及 start_epoch，不将恢复成功当作既成事实。监控 run 47378181073 重新执行请求已成功。保持原50轮对照定义、不抢占其他任务、不重复缓存。


### 2026-12-05 B组50轮正式完成

原 run 47378099734 的重试 job 145539055817 已 success，真实日志第39轮第1步恢复、最终 V4_FULL50_COMPLETE geometry 50。第50轮训练 Loss=0.740253，support BCE=0.000008425、Dice loss=0.000021936、offset=0.101435、intersection=0.055940、subdivision=0.582858；365条验证条件平均 Structure IoU=0.721187、Recall=0.852054、Precision=0.823741、标准化 Latent MAE=0.846180、raw MAE=4.415391；峰值 allocated=7265.01MiB、每轮133.50s。第20轮至50轮验证IoU基本平台，训练结构损失近零，存在过拟合迹象。CI success 仅确认训练流程完成，不等于几何/拓扑通过，最终20病例几何报告仍待监控采集。A job 145539055538 仍运行中，实时日志404，未确认优化步数。保留现有实验，不新增训练或改变监督。


### 2026-12-05 A组GPU调度根因与B组独立推理

用户要求解决A组并实际推理B组。只读诊断 run 47484694695 成功：L40S free 45020MiB、util 0%，唯一计算进程为 /usr/lib/sindredesklite/sindredesklite（PID 912319，464MiB），原A组以任意计算进程存在即等待而阻塞，未发现 A report/last.pt/best.pt；B组50轮 report/last.pt/best.pt 存在。提交 ac0be1f 新增 A 专用 workflow v4_a_resume.yml（run 47484779297）：严格 checkout 原对照源码 95c740aa、复用共享缓存及 UUID flock，仅允许已核实远程桌面可执行文件及总上下文<=1024MiB、空闲显存>=32768MiB、util<=10%，连续三次满足才开始；未知进程仍等待，绝不终止远程桌面或其他任务。使用原 v4-full50 concurrency group 替代无训练进展的旧 A（B 已完成），不改变原始模型、损失、数据、种子及50轮训练参数。新A实际训练启动仍待确认。
B原训练最终监控：20/20自由解码，平均 Surface P95=1.715048mm、颈缘最大误差均值1.542373mm、严格拓扑0/20。新增 tests/infer_v4_b_full50.py 及 workflow v4_b_inference.yml（run 47484740474），独立从 best.pt 与 last.pt 加载权重，各20原始holdout病例，条件仅颈缘与扫描点云及FDI，使用条件帧、预测稀疏坐标及官方冻结decoder，GT仅在预测后用于测量与相同视角对比。输出40份原始预测PLY、两角度共8张三列对比PNG及每例指标，原始病例及渲染仅保留服务器，CI仅上传去标识化数字报告；不修复或替换预测以掩盖问题。B实际推理任务已启动，独立验收待完成。保持其他任务不受影响。

B 独立推理 run 47484740474 已 success：best 与 last 各20/20，0执行错误；best 平均 Surface P95=1.575554mm、颈缘最大误差均值1.394702mm、topology 0/20、均时61.39ms；last 对应1.689432mm、1.508385mm、0/20、33.70ms。独立推理使用条件重算 FDG frame 和固定种子，与训练期评估有少量差异；不得混用数据。渲染由脚本完成，40预测PLY及8张预览留服务器 /home/elos/project/ToothForge3D/outputs/regression/runs/v4-b-inference-47484740474-1/，报告 artifact 15917856986。尚未直接打开服务器渲染图，不能据指标判断具体形态缺陷；两组B权重均未达到几何与拓扑验收。


### 2026-12-05 A组28轮取消及断点恢复

A run 47484779297 job 145563865316 实际已通过GPU调度并训练，完成28轮；29轮400步后于 UTC 07:10:54 被取消，日志明确 operation was canceled，未见训练异常，取消发起者仍未知。第28轮平均Loss=0.381085，验证 IoU=0.640049，Recall=0.746590，Precision=0.819045，Latent MAE=0.751578；第25轮 IoU=0.722136、MAE=0.731372，第12轮 MAE=0.698960。过拟合迹象需结合真实几何验证。已通过 GitHub rerun_workflow_job 恢复同一 run，复用原源码、缓存及输出目录，预期从第29轮恢复，实际恢复日志待确认；不改网络或训练参数，不重复启动其他任务。


### A组独立权重诊断：早期优势与后期结构退化

诊断 run 47499718065 已 success，使用闲置4090，不中断L40S。best为epoch25，last快照为epoch47。365条件独立验证：best BF16/FP32 IoU=0.721331/0.722697、空预测0/365、标准化Latent MAE=0.731598/0.731180；last BF16/FP32 IoU=0.240749/0.245275、空预测242/365及240/365、MAE=0.833388/0.832844。BN使用批次统计的FP32 IoU best=0.722945、last=0.212839；仅128训练条件重新校准BN后FP32 IoU best=0.722623、last=0.215675，未恢复，BF16及BN运行统计不是主要原因的证据较强。所有预测数值有限，last的结构logit最大绝对值75.28，表明结构预测明显退化；尚不能确定梯度冲突、过拟合或其他训练机制的具体贡献。独立20例自由解码：A best 20/20、Surface P95均值1.359673mm、颈缘最大误差均值0.804019mm、严格拓扑0/20；last仅1/20成功，不能将该单例误差与20例平均比较。B best独立推理20/20、1.575554mm、1.394702mm、拓扑0/20；A早期权重几何误差相对更低，但不同诊断固定随机种子，仍需最终同种子成对比较。保留epoch25权重，后续优先查结构logit阈值与训练/验证差异、结构与latent梯度贡献，避免盲目延长训练或换网络。诊断不修改原权重。


### 2026-12-05 A组50轮正式完成

A run 47484779297 job 145592548001 success；UTC 08:40:46 日志 V4_FULL50_COMPLETE latent 50，第50轮910步，按每轮910步累计45500步（含断点恢复的逻辑步数）。最终平均训练Loss=0.232941，验证Structure IoU=0.108314、Recall=0.127510、Precision=0.124429、标准化Latent MAE=0.852944、raw MAE=4.450208；第50轮峰值allocated=6150.66MiB、训练184.32秒。B最终IoU=0.721187、MAE=0.846180，结构泛化明显更稳定；A epoch25 best 独立几何指标优于B best，但两者推理随机种子不同，均严格拓扑0/20。不同Loss定义与GPU不可直接比较。A epoch47 last诊断仅1/20自由解码成功，不代表epoch50最终权重；最终同种子几何对照及实时监控报告尚未核实。保留两组权重，不修改训练方案。


### B组扩大真实数据训练及效率优先（2026-12-05）

用户要求基于B组几何监督扩大训练并最大化效率。只读数据与硬件盘点 run 47503683438 已通过：当前 /home/elos/project/ToothForge3D/datasets 仅存在 molar6_220.db 原库和同一220例修复库，不是440个独立病例；未在项目datasets及/home/elos/project/datasets发现额外可用大规模LMDB。A/B原实验均完成50轮，原best存在。L40S空闲45020MiB，4090空闲22843MiB，磁盘剩余7.0T。扩大真实病例训练尚未启动，禁止把旋转/增强重复计为新病例或把验证病例重新混入训练。保留B原最优权重和官方Decoder，原32维latent及256³分辨率、512宽8层、BF16+PTv3 FP32、纯Geometry+Structure监督不变。
提交 ea922b1、f0b861e 新增 tests/benchmark_v4_b_throughput.py 与 v4_b_throughput.yml，run 47503758028，两个Runner分别锁L40S/4090，已核验低显存远程桌面进程允许共存，不抢其他训练。用原B best及1024条确定性真实训练条件子集做端到端完整forward、几何反传、梯度裁剪及fused AdamW更新。测试batch4/8/16/24/32（L40S追加48/64）及Decoder activation checkpoint开关，4步预热20步计时，记录真实samples/s、P50/P95步耗时、峰值allocated/reserved、有限loss及非零几何梯度，显存保留15%余量后按实测吞吐选择配置。每配置独立恢复原B best，不保存试验模型，不污染原训练。双卡先各自单卡benchmark，不未经实测承诺DDP收益。新大库需实际挂载/传输并校验真实FDI、病例级去重和划分、开放冠及真实颈缘，再进入可恢复的批量FDG缓存与训练；沿用B权重时保留原latent归一化统计或作显式等价迁移。未确认新增病例数据来源及训练性能结果，不宣称已经完成扩大训练。


### B组碎片化隔离验收

用户现场查看：gt_support_pred_latent.ply、predicted.ply 破碎；intersect_support_gt_latent.ply、oracle_vae.ply 有少量孔洞但形态可用。三病例隔离 run 47505015238 已 success，16/26/36牙各1例，六种原始输出无修复。真实参考和 native FDG、oracle VAE 各3/3单连通；oracle VAE surface P95 分别0.031400/0.023437/0.026593mm；真实latent加预测/真实support交集连通体1/1/2，最大面积比100%/100%/99.9978%，P95 0.089105/0.460713/0.040517mm；真实support加B预测latent产生381/431/508个面连通体，最大面积比18.67%/5.61%/7.39%；全预测产生423/507/612个连通体，最大面积比6.10%/6.83%/7.25%。说明B预测latent是已隔离出的主要碎片化来源：即使提供正确support仍破碎。交集测试排除了假阳性support，不能据此认为结构分支已无问题。官方VAE本身仍存在孔洞/边界缺陷，不能称为临床验收通过。下一步建议保留V4架构和冻结官方decoder，对比直接latent监督与geometry辅助的联合监督C组，并先以真实独立病例网格连续性门禁筛选；尚未实施C组，不应继续盲目扩大B纯几何监督训练。结果目录 /home/elos/project/ToothForge3D/outputs/regression/runs/v4-b-isolation-47505015238-1/。


### B/C双卡追加50轮对照（2026-12-05）

按用户要求，同时继续B组与新增C组。已完成双卡吞吐测试47503758028：4090 batch4关闭decoder checkpoint为29.24 samples/s、batch8关闭为31.72；L40S batch4关闭为28.63、batch8关闭为9.74、batch16关闭为13.50。较大batch OOM后可能保留异常路径显存，后续OOM不能单独作为可靠容量上限，L40S大batch测速亦需隔离复测。为公平及避免显存风险，两组共同采用batch4、关闭decoder activation checkpoint，保留BF16、PTv3 FP32、Fused AdamW。B(4090): Structure+Geometry；C(L40S): Structure+Latent（含原cosine项）+0.1 Geometry。共同以B原best.pt及相同归一化统计、数据、随机种子初始化，重置优化器与调度器，lr 1e-4 cosine至1e-5，追加50轮，非原optimizer无缝续训。原200训练病例、20验证病例及已验证缓存保持不变；无新增真实病例。每轮365验证条件增加空预测统计，第1轮及每5轮做20例独立自由解码，记录连通体、最大面积占比、有效面数、误差及拓扑，保存原始PLY。best优先20例完整成功、主连通体面积>=95%的病例数、平均主连通体面积比，再比较表面P95；不将研究门禁等同临床可用。两组独立UUID锁、原始权重只读、输出隔离、断点可恢复，未改变V4架构及官方冻结VAE。训练入口cfe0679，启动工作流提交538e9e7，触发后待核实实际训练步数。


B/C中途状态（2026-12-05 11:36 UTC，只读快照47507840201 job145659506662）：原run47505930994两job被取消，B完整41轮、第42轮500步；C完整28轮、第29轮300步。日志仅记录operation was canceled，未确认取消来源。两组report.errors为空且last.pt/best.pt存在，起始权重均为原B epoch15 SHA256 a19083927166fd28669598a8559676d539f2b3dcfacec820448b083a2fe72b11。B40几何20/20，平均324连通体，最大面积16.862%，P95 1.7623mm；C25几何20/20，194.1连通体、32.4448%、P95 1.9044mm；公平同轮B25 376.4/16.4799%/1.6697mm，C更连续但误差更大。C20最大面积35.6741%，C25有所退化。两组连续病例及拓扑通过均0/20，不能称为可用。B41 train loss0.751008，val IoU0.714015、latent MAE0.849227；C28 train loss0.748505，val IoU0.718672、latent MAE0.808472；不同损失定义不直接比较loss。已请求原run失败job重跑，GitHub成功响应，新B job145659580932、新C job145659581113，尚需核实checkpoint加载及B42/C29首步，不重复启动其他run。


### D组水密目标试验（2026-12-05）

用户明确授权启动D组。脚本f5f1bce、工作流3d2134d，run47518070952，独立锁RTX4090，保留C组训练；仅在GPU无其他compute进程时启动。使用原Z-only坐标与病例划分。MeshLib仅填充实际边界环，严格核实原始顶点及原始面保持不变、单连通、所有边双面、绕向、退化和自交检查；多环可能同时补齐，报告补洞数量，不擅自重建外冠。ClosedFDG实验子类保留封底，不走原开放冠自动裁剪，固定原256³条件坐标帧、官方encoder/decoder。三个独立验证病例16/26/36牙输出reference_open、reference_closed、native_closed、oracle_closed、oracle_open、comparison.png。重建研究门禁：三例输入严格水密、官方closed oracle最大面积比>=99%、表面P95<=0.15mm（此门禁不等同解码网格严格水密，另记开放边和拓扑）。通过后用一个训练病例四个同roll条件，B原best权重及原latent统计，batch4、BF16+PTv3 FP32、冻结decoder、联合损失structure+latent+0.1geometry、AdamW lr1e-4，300步拟合，0/1/50/100/200/300步输出原始自由解码；拟合研究门禁面积比>=95%、P95<=0.5mm、support IoU>=0.9。仅属单病例拟合，不证明泛化。试验报告及网格输出隔离，原B/C权重不变。D全量训练尚未启动，待真实门禁结果；原有开放冠生产流程不变。B续训50轮完成，C恢复后继续，原run47505930994。 


### B/C完成及D组水密对照结论

B/C原run47505930994两组断点续训50/50成功。B50平均连通体310.75、最大面积19.8076%、表面P95 1.791896mm、val IoU0.714761、latent MAE0.850784；C50平均连通体145.75、最大面积35.7524%、表面P95 2.106938mm、val IoU0.715360、latent MAE0.820622。两组20例拓扑与连续病例均0/20，C连续性改善但表面精度退化，不建议盲目延长。
D首次47518070952封底16牙91个退化面，26/36通过封底及oracle保真研究门禁，VAE解码仍非严格水密。非破坏性扇形封底回退f49dab7、run47518294973三病例重建门禁通过，单病例300步拟合面积61.7161%、359连通体、P95 0.936413mm，拟合门禁未通过。
MeshFix CPU首次47518405371缺依赖，隔离安装sindre_bind==2.0.0后47518800449实测成功（不修改共享ai环境）：16牙fill/full均55退化面不通过；26牙fill有4自交面，full通过、原外冠max 0.003905mm；36牙fill/full均通过。建议按质量门禁择优，不将全流程修复等同无损补洞。
匹配实验47518830420（89df544/aeba0c9）使用同一训练病例、四条件、相同B best及原统计、联合监督、各2000步，开放冠最终231连通体、面积50.7427%、11008面、latent MAE0.417437、surface P95 0.925538mm、pred-to-reference P95 0.194874mm；水密冠226连通体、面积94.5192%、20604面、latent MAE0.366795、surface P95 0.945723mm、pred-to-reference P95 0.130397mm。水密1000/1500/2000步面积88.41/91.87/94.52%，明显优于开放冠44.05/52.28/50.74%。两组support IoU1.0但拟合研究门禁（面积>=95%、P95<=0.5mm）均未通过，水密仍3206开放边、171非流形边。注意目标表面不同，面数和双向距离不完全同口径；单病例拟合不代表独立泛化。原始网格留在 /home/elos/project/ToothForge3D/outputs/regression/runs/v4-d-matched-47518830420-1/{open,closed}/train_case/。建议下一步验证多训练病例小规模拟合、独立验证外冠误差及缺失覆盖率，不直接批训或宣称可用。


### D组50轮与颈缘裁剪并行（用户授权）

D50 cache提交059ac31、训练46abbc5、裁剪0f95c09，训练workflow 29c5ace run47523327993，CPU裁剪workflow 16807f2 run47523332475。保留原200训练/20验证独立病例及3640/365条件，880个独立roll目标；使用单独v4_d_watertight_cache_v1，不污染A/B/C；原始外冠保持不变，优先MeshLib封底，失败尝试已验证边界扇形封底，严格水密、退化、绕向及自交门禁，失败目标不静默跳过，全部缓存成功才进入50轮。MeshFix已独立验证但仍非全病例通过，本次不作为默认封底。固定RTX4090锁、batch4、B原best权重及原归一化、结构+latent+0.1geometry、lr1e-4 cosine至1e-5、BF16+PTv3 FP32、冻结官方decoder。每1/5轮20例自由推理，保留raw及裁剪输出，裁剪成功病例数优先选择best。独立CPU审计3例真实封底/3例VAE封底及D单病例2000步输出，沿非平面颈缘line用SindrePy cut_mesh_by_meshlib，按固定+Z咬合方向选冠侧，不使用GT选择；双向边界误差、原外冠点采样覆盖率、偏离原冠点比例、单连通和开放拓扑验收；原始研究门禁margin max<=0.3mm、boundary P95<=0.3mm、0.2mm内覆盖>=95%、偏离<=5%，不等同临床验收。D50提交已触发，尚未核实缓存完成、训练首步、裁剪结果；不宣称50轮已开始梯度更新。


### B2：Fibonacci 16视图可微几何监督（用户授权）

D50原缓存694/880通过，111封底失败、75源拓扑不合格，未开始训练；裁剪专项0/7严格通过。用户人工查看D2000仍明显破碎。用户确定回到开放冠B方案，采用PyTorch3D正交256×256、Fibonacci 16相机、Mask/Depth/Normal（法线直接颜色，无光照）监督，不加Latent/Chamfer。脚本8eb9ccd、workflow b0bd2c4 run47526319545。同一训练病例4条件、相同原B best及归一化、lr1e-4、batch4、2000步，B2和纯B基线各自重置模型/优化器。原B Structure+FDG offset/intersection/subdivision保留，B2附加mask L1软轮廓、depth SmoothL1（共同有效像素，归一化相机深度）、normal unsigned cosine（共同物体坐标系，原O-Voxel绕序不可靠，暂不监督符号），权重1/10/1。每步从batch4轮换一个条件渲染全部16视图，每4视图分块；真实渲染一次缓存。视图分支使用预测support和全新SparseTensor自由细分、预测硬交线，O-Voxel train=True可微四分面中心，梯度至offset/split及latent，不宣称离散拓扑选择可微，仍用原B局部监督训练拓扑。每项视图loss首步必须有有限非零latent梯度，失败停止；每检查点输出原始自由推理PLY及16组mask/depth/normal PNG，严格对比实际几何。GPU UUID锁4090，不覆盖B/C/D。优先已有PyTorch3D，缺失则独立临时目录编译官方固定commit590f163，不修改共享ai环境；环境兼容、首步及最终结果尚待核实。单病例拟合不代表泛化，未授权直接全量50轮。


### B2训练效率专项（用户要求）

原B2 run47526319545仍执行，不取消或重复启动。提交aad8edf、c9a9008新增独立L40S端到端吞吐对照 run47526500852，保持16视图、256分辨率、batch4、每步1条件16视图和原loss，比较原4视图分块、优化16/8/4视图分块。优化项：法线仅计算一次、只插值最近可见面的法线（软轮廓仍使用8层）、去掉不合理的固定200000 faces-per-bin预分配，使用默认容量。每候选独立进程、相同B best起点，先对同一预测网格验证原/优化loss及顶点梯度数值等价，检查各视图loss对latent梯度，4步预热+12步实测完整前向反向AdamW步，按实测吞吐且峰值reserved<=90%显存选择。L40S结果不得直接当作4090最优配置，后续需实际4090复测。暂未得到真实性能或显存数字，不为占满显存牺牲吞吐，不减视图、分辨率或监督项。


### B2完成5000步及B3真实拓扑引导（2026-12-05）

B2原4090同病例2000步对照47526659917完成。纯B/B2主连通面积8.235%/15.395%、连通体646/637、非流形边77/29、P95 .566138/.583083mm、颈缘最大误差.612857/.917748mm。L40S优化16视图容量测试47527174982，batch4/8/16为22.33/22.57/22.28 samples/s，batch32 OOM。按用户授权迁移L40S batch8从B2 step2000恢复model/AdamW，原断点未保存RNG，跨卡与batch变化非逐位续训；同病例5个不同条件循环补齐8，两个条件各16视图。47528036528在2150步后无重叠异常，修复后47530876513成功5000步，累计2次无重叠，最终loss .891208、Structure IoU1、latent MAE .817826、主面积15.8498%、635连通体、P95 .565278mm、颈缘.792450mm、55非流形边、3915开放边。仍严重破碎，不继续加步。原始输出 /home/elos/project/ToothForge3D/outputs/regression/runs/v4-b2-5000-47530876513/step_5000/predicted.ply。

B3用户授权P0及官方共享权重。官方固定版本75fbf018的256配置已核对：offset .01/intersection .1/每级subdivision .1/mask1/depth10/normal1；自有structure BCE1 dice.5，保留B2损失定义，不引入KL/SSIM/LPIPS。4090 batch4同B原best、同病例4条件和种子、2000步，冻结Decoder，复用GT坐标及细分解码输出，GT intersection构建可微网格，独立自由推理。首run47533590136 step0：free 473连通体/面积5.023%/P95 .770782mm/颈缘1.140772mm；GT-guided 1连通体/100%/.054621mm/.111741mm，但69非流形边、11680绕序冲突，不能称为合格。free 32/64/128/256坐标召回89.98/63.77/10.26/3.03%，intersection和有效quad召回均.31236%，GT routing intersection召回94.196%，提示主要瓶颈在自由细分误差累积，不等同证明所有病例。首步软光栅无重叠失败，修复7c39e38/441dbfb分开软轮廓和硬可见深度法向，保留非零梯度门禁，retry47534164259已启动CI，实际step待核实。监控af5f062只读采集B2/B3。单病例结果不代表泛化，未授权全量训练或新架构。


### B3 与 B3-NV 2000步最终结果（2026-12-05）

B3 run47534164259、B3-NV run47535736335均success，真实同病例、4条件、2000步、同B best初始化，不同GPU及渲染机制。B3-NV采用nvdiffrast rasterize+antialias mask，保留原正交16视图256²及B3损失定义和权重；首run47535536871通过相机IoU99.89%及真实mesh内部alpha99.79%，但depth梯度未通过，未更新权重。a09fb51/69d9f21/c77f169修复近退化投影重心梯度并检查前向等价及顶点/latent梯度，retry最终成功。B3/B3-NV最终loss .309794/.255285，mask .049653/.000382，depth .001585/.000509，normal .045144/.046325；不同渲染器loss不直接等价。自由解码B3/B3-NV分别672/681连通体、主面积4.9731%/4.3339%、P95 .597820/.577899mm、颈缘最大误差 .844562/1.010601mm、非流形边25/37；GT引导均1连通体、主面积100%、P95 .041714/.042386mm、颈缘 .106215/.106431mm，均仍69非流形边、441开放边、11680绕序冲突。自由32/64/128/256³召回B3 100/99.64/27.95/10.41%，B3-NV 100/99.58/26.11/9.61%；有效quad召回1.774%/1.465%。B2 5000步仍严重碎片，但主面积15.85%。渲染器修复没有解决自由细分瓶颈，不能宣称生成合格。下一步建议先用相同病例真实latent与预测latent独立扫描128/256 subdivision logits及阈值、精确率/召回率、逐层oracle替换，排除实现错误；再根据证据选择latent分布约束、拓扑损失调整或有限Decoder微调，未经授权不直接新增训练架构。两组原始权重和输出保留，停止盲目延长训练。

# 数据集元数据（可直接粘贴到数据平台表单）

## 中文

**标题**：基于几何与语义协同的单视图三维复原与理解——代码与样例数据

**作者**：黄文全（Huang Wenquan）；李腾（Li Teng，指导教师）

**类型**：Dataset / Software

**版本**：v1.0（2026-12-23）

**许可**：代码 MIT；数据与结果 CC BY 4.0

**关键词**：单视图三维复原；点云补全；文化遗产数字化；3D 高斯表征；扩散先验；跨模态注意力；构件级语义理解

**描述**：
本数据集为博士学位论文《基于几何与语义协同的单视图三维复原与理解方法研究》的配套材料，包含四部分内容：
（1）各章方法的核心实现代码，覆盖深度—法线—边界三类先验的协调约束与高斯优化、几何锚定跨模态注意力（GACA）、以得分函数为可加权正则的残损补全，以及 PCN-8 与 SnowflakeNet 的适配脚本；
（2）样例输入 49 例，覆盖 10%–60% 六档残损与古建筑构件、青铜器、陶瓷器、石窟造像、玉器、壁画六类遗产对象，含跨档递进样例与陶瓷替代集样例，附 SHA-256 清单；
（3）第五章主结果与四组消融（去边界约束、去平滑项、去预热、去扩散先验）的逐样本评测记录，可据此重算论文 5.4 节的分组统计；
（4）论文插图与复现说明。
完整训练集、测试集、训练权重与第三方模型权重不在本数据集内；论文正文按培养单位要求不公开。代码与说明同时发布于 https://github.com/hwqwlsu/geom-semantic-3d-heritage 。

**关联**：GitHub 仓库 https://github.com/hwqwlsu/geom-semantic-3d-heritage

---

## English

**Title**: Companion code and sample data for "Geometry–Semantics Co-Driven Single-View 3D Restoration and Understanding"

**Authors**: Huang Wenquan; Li Teng (supervisor)

**Version**: v1.0 (2026-12-23)

**Licence**: MIT (code); CC BY 4.0 (data and results)

**Description**: This dataset accompanies the PhD dissertation *Geometry–Semantics Co-Driven Single-View 3D Restoration and Understanding*. It contains (1) core implementations for each chapter, including coordinated depth–normal–boundary priors with Gaussian refinement, geometry-anchored cross-modal attention (GACA), score-function regularisation for damaged-region completion, and PCN-8 / SnowflakeNet adaptation scripts; (2) 49 sample inputs spanning six damage levels (10%–60%) and six heritage categories, with a SHA-256 manifest; (3) per-case evaluation records for the main results and four ablations of Chapter 5; and (4) selected figures and reproduction notes. Full training/test sets, model weights and third-party weights are not included; the dissertation text itself is not publicly released, in line with institutional policy. Code and documentation: https://github.com/hwqwlsu/geom-semantic-3d-heritage

---

## 文件清单（上传用）

| 文件 | 大小 | 说明 |
| --- | --- | --- |
| `thesis_data_sample_20261223.zip` | 98.3 MB | 六档残损 × 六类 × 8 对象的样例输入（288 个 npz） |
| 仓库快照（可选） | 39.6 MB | GitHub 仓库 `v1.0` 的 zip 快照 |

建议同时上传仓库快照，便于数据平台独立存档；若平台限制单文件大小，只传样例包，并在描述中给出 GitHub 链接。

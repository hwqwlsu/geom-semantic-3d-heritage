# 基于几何与语义协同的单视图三维复原与理解方法研究 — 代码与数据

本仓库是博士学位论文《基于几何与语义协同的单视图三维复原与理解方法研究》（作者：黄文全；指导教师：李腾）的配套材料整理版，包含各章实验的核心代码、样例数据、逐样本结果与部分论文插图。

- 论文正文：按培养单位要求暂不随仓库公开；引用信息见 [CITATION.cff](CITATION.cff)
- 数据样例包：`thesis_data_sample_20261223.zip`（288 个样本，约 98 MB，见 Release）
- 数据存档：本仓库同步存档于 Mendeley Data，DOI: [10.17632/dz6dmtmvks.1](https://doi.org/10.17632/dz6dmtmvks.1)
- 完整数据：见 [DATA.md](DATA.md)（数据集来源、许可以及获取方式）

## 目录结构

```
code/ch3_geometry_priors/   第三章 多类几何先验协同约束（train / geometry / gauss / priors / render / metrics / eval）
code/ch3_rendering/         第三章 数据集渲染与相机工具（render_shapenet.py, camera_utils.py）
code/ch4_gacnet/            第四章 图像引导补全的 PCN-8 适配与资产构建脚本
code/tools/                 论文插图生成脚本（数据集构成图、技术路线图）
data/sample_inputs/         样例输入：6 档残损 × 6 类遗产对象，含跨档递进样例与陶瓷替代集样例
data/priors/                先验缓存样例（.npy）
data/manifest.csv           样例清单（类别、档位、字节数、SHA-256）
results/ch5_ablation/       第五章消融与主结果的逐样本记录（JSON）
results/tables/             第五章汇总表（b3_tables.json / b3_summary.md）
figures/                    论文插图（已压缩到 ≤1600 px 宽）
scripts/verify_manifest.py  样例数据完整性校验
```

## 快速开始

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 校验样例数据完整性（比对 manifest 中的 SHA-256）
python scripts/verify_manifest.py

# 读取一个样例
python - <<'PY'
import numpy as np
z = np.load('data/sample_inputs/ch3d_40/古建筑构件_00a6f63bd4e049cd98427b00c4275cc3_40.npz')
print({k: (z[k].shape, z[k].dtype) for k in z.files})
PY
```

## 各章与代码的对应

| 章 | 内容 | 本仓库对应 |
| --- | --- | --- |
| 第三章 | 深度—法线—边界三类先验的协调约束 + 高斯优化 | `code/ch3_geometry_priors/`、`data/sample_inputs/`（多档样例） |
| 第四章 | 几何锚定跨模态注意力（GACA）与 GAC-Net | `code/ch4_gacnet/`（PCN-8 适配、资产构建、结果抓取） |
| 第五章 | 以得分函数为可加权正则的残损补全 | `results/ch5_ablation/`、`results/tables/` |
| 第六章 | 构件级语义解析与语义闭环 | 论文正文；仓库提供样例输入与插图 |
| 第七章 | 三个遗产对象的复原—理解链路案例 | 论文正文 |

## 结果文件说明

`results/ch5_ablation/*.json` 为逐样本记录，每条含 `uid`、`dataset`、`variant`、`target_ratio`、`actual_ratio`、`radius`、`cd_*` 等字段；`variant` 标识消融变体（完整模型 / 去边界 / 去平滑 / 去预热 / 去扩散先验）。字段含义见 [DATA.md](DATA.md)。

## 已知限制

1. 本仓库为**整理版**而非一键复现包：未包含训练权重、第三方模型（SAM ViT-B、SnowflakeNet 扩展）与完整数据集，相关文件按各自许可单独下载。
2. 代码按章裁剪，保留了方法实现与实验调度部分，去除了与论文无关的部署脚本；未在发布前做端到端重跑验证，若与论文数值存在差异请以论文为准并提交 Issue。
3. `figures/` 仅收录不含真实文物影像的插图；含真实遗产影像的图件受拍摄与馆藏单位授权限制，未公开。
4. 数据集中的三维资产来自 Objaverse、ShapeNet 等公开来源，各自许可不同，再分发前请阅读原始许可。

## 许可

- 代码：MIT，见 [LICENSE](LICENSE)
- 数据与结果：CC BY 4.0，见 [LICENSE-DATA.md](LICENSE-DATA.md)

## 引用

```bibtex
@phdthesis{huang2026geometry,
  title  = {基于几何与语义协同的单视图三维复原与理解方法研究},
  author = {黄文全},
  year   = {2026},
  note   = {博士学位论文}
}
```

机器可读版本见 [CITATION.cff](CITATION.cff)。

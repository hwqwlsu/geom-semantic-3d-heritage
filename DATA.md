# 数据说明

数据存档：Mendeley Data，DOI [10.17632/dz6dmtmvks.1](https://doi.org/10.17632/dz6dmtmvks.1)（与 GitHub 仓库 `hwqwlsu/geom-semantic-3d-heritage` 内容一致）。

## 1. 数据来源

| 数据 | 用途 | 规模（论文） | 原始来源 | 许可 |
| --- | --- | --- | --- | --- |
| Objaverse 陶瓷替代集 | 第三章主实验 | 第三章测试划分 | Objaverse (https://objaverse.allenai.org) | 各资产独立许可（CC0 / CC BY / 其他），逐资产遵循原许可 |
| PCN-8（ShapeNetCore.v2） | 第四章跨模态融合 | 3373 / 399 / 1602 模型 | PCN (https://gateway.infinitescript.com/?page=single_object)、ShapeNet | ShapeNet 非商业许可 |
| SHREC 2021 | 第五章残损补全 | 数据集公开划分 | SHREC 2021 Track | 依官方条款 |
| CH-Single3D | 第五章、第六章 | 48 个样本（每类 8 例） | 本文构建的文化遗产单视图数据集 | 暂不公开，复现验证可联系作者 |

完整的训练集、测试集与逐样本中间结果不在本仓库内（体积超限），按上述来源分别获取。CH-Single3D 暂不公开，如需用于复现验证请联系作者。

## 2. 样例输入（`.npz`）字段

每个 `.npz` 表示一个"残损—真值"配对样本，点云单位球归一化。

| 键 | 类型 / 形状 | 含义 |
| --- | --- | --- |
| `gt` | float32, (16384, 3) | 完整真值点云 |
| `partial` | float32, (N, 3) | 残损后的可见点云（N 随档位变化） |
| `hole_gt` | float32, (M, 3) | 真值中属于缺失区域的点 |
| `hole` | bool, (16384,) | 与 `gt` 对应的缺失掩膜 |
| `center` | float32, (3,) | 归一化前的点云中心 |
| `radius` | float32, () | 归一化半径 |
| `actual_ratio` | float32, () | 实际缺失比例（按点数统计） |
| `n_missing` | int32, () | 缺失点数 |
| `seed` | int | 该样本生成时使用的随机种子 |
| `level` | int | 设定的残损档位（10/20/30/40/50/60） |
| `category` | str | 遗产门类（古建筑构件、青铜器、陶瓷器、石窟造像、玉器、壁画等） |
| `uid` | str | 资产唯一标识（与 Objaverse 资产 ID 对应） |

文件名格式：`<类别>_<uid>_<档位>.npz`。`data/manifest.csv` 列出全部样例及其 SHA-256。

## 3. 结果文件（`.json`）

`results/ch5_ablation/*.json` 为 JSON 数组，每个元素对应一个"样本 × 变体"的评测记录：

| 字段 | 含义 |
| --- | --- |
| `uid` | 样本标识 |
| `dataset` | 数据来源（如 `ch3d`） |
| `variant` | 消融变体标识（完整模型 / `no_bnd` 去边界约束 / `no_smooth` 去平滑 / `no_warmup` 去预热 / `no_diff` 去扩散先验） |
| `mask_mode` | 缺失区域的给定方式（`known` 表示掩膜已知） |
| `prior_init` / `prior_init_t` | 是否使用先验初始化及其时间步 |
| `diff_prior_weight` | 扩散先验权重（0 表示不使用） |
| `target_ratio` / `actual_ratio` | 目标与实际缺失比例 |
| `radius` | 归一化半径 |
| `cd_*` | 倒角距离相关指标（整件 / 孔洞区，单位以论文表格标注为准） |

`results/tables/b3_tables.json` 为第五章汇总表，`b3_summary.md` 为其可读版本。

## 4. 使用限制

1. 三维资产与真实遗产影像的著作权不属于本文作者，**再分发前请确认原始许可**；
2. 涉及馆藏文物的影像不在本仓库内；
3. 引用本文数据时请同时引用原始数据集。

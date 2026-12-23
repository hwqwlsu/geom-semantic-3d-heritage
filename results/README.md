# results — 与论文各节的对应关系

| 文件 | 内容 | 对应论文位置 |
| --- | --- | --- |
| `ch5_ablation/ch3d_full_adapt035.json` | 完整模型（40% 档）的逐样本记录 | 5.4 主结果 |
| `ch5_ablation/ch3d_nobnd_adapt035.json` | 去掉边界连续性约束 | 5.4.4 消融 |
| `ch5_ablation/ch3d_nosmooth_adapt035.json` | 去掉平滑项 | 5.4.4 消融 |
| `ch5_ablation/ch3d_nowarmup_adapt035.json` | 去掉预热阶段 | 5.4.4 消融 |
| `ch5_ablation/ch3d_nodiff_hi.json` | 去掉扩散先验（高档残损） | 5.4.4 消融 |
| `tables/b3_tables.json` | 汇总表数值 | 5.4 各表 |
| `tables/b3_summary.md` | 汇总表可读版本 | 5.4 各表 |

说明：

1. 文件名中的 `variant` 与消融设置按论文 5.4.4 节的命名对应；如需逐条核对，请以论文表格为准。
2. `cd_*` 字段的计量单位在各章不同（第三章 ×10⁻³，第四至六章 ×10⁻⁴），跨章数值不可直接比较，详见论文 2.5.1 节与各表表注。
3. 记录为逐样本粒度，便于重新做分层统计（按类别、按档位、按可见点占比）。

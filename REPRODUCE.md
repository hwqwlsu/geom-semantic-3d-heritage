# 复现说明

## 环境

```bash
pip install -r requirements.txt
```

CUDA 11.8 / PyTorch 2.1 及以上；如使用 SnowflakeNet 的解码扩展，需按 `code/ch4_gacnet/build_snowflake_ext.sh` 本地编译。

## 第三章（多类几何先验）

1. 准备数据：按 `DATA.md` 获取 Objaverse 陶瓷替代集，或将 `thesis_data_sample_20261223.zip` 解压后的
   `sample_inputs/damage*/*.npz` 放入同一目录结构；
2. 预处理：`python code/ch3_geometry_priors/prepare.py --data <数据目录>`；
3. 训练：`python code/ch3_geometry_priors/train.py --data <数据目录> --epochs 50 --seed 42`；
4. 评测：`python code/ch3_geometry_priors/eval.py --ckpt <权重> --data <数据目录>`。

## 第四章（GACA / GAC-Net）

1. `python code/ch4_gacnet/make_pcn8_assets.py` 生成 PCN-8 的单视图资产；
2. `python code/ch4_gacnet/adapt_pcn8_snow.py` 完成基线适配；
3. 训练与评测脚本随论文实现，未全部收录，请以 `code/ch4_gacnet/` 中的脚本与论文 4.3.3、4.3.4 节为准。

## 第五章（扩散先验正则）

逐样本结果见 `results/ch5_ablation/`；`variant` 字段区分完整模型与四组消融（`no_bnd`、`no_smooth`、`no_warmup`、`no_diff`）。
可直接用这些记录重算论文 5.4 节的分组统计（按 `category`、`target_ratio`、`actual_ratio` 分组）。

## 已知差异

本仓库为整理版：训练权重、SAM 权重与部分调度脚本未收录，端到端数值未在发布前重跑。
若结果与论文不一致，以论文表格为准，并欢迎提交 Issue。

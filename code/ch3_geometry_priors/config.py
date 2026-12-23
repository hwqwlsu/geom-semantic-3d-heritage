# -*- coding: utf-8 -*-
"""第三章（多类几何先验协同约束的单视图三维复原）全局配置

坐标与单位约定
  - 物体坐标：bbo 中心居中，最大绝对坐标 = TARGET_RADIUS（与第五章评测口径一致）
  - 相机：OpenCV 约定，K / w2c；相机在 +x 方向、仰角 ELEV
  - 深度：相机 z（>0 有效）；评价时预测点云与 GT 点云各自归一化到单位球，
    因此 CD/F-score 对单视图的绝对尺度不确定性不敏感（论文 3.4.4 已声明该限制）
"""
import os

PKG = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(PKG)

# ---------- 数据 ----------
DATA_ROOT = os.environ.get("CH3_DATA", os.path.join(ROOT, "ch3_data"))
GLB_DIR = os.environ.get("CH3_GLB", "/root/autodl-tmp/ceramic_glbs")
CACHE_DIR = os.path.join(DATA_ROOT, "cache")      # 每样本 npz
SPLIT_JSON = os.path.join(DATA_ROOT, "split.json")
MANIFEST = os.path.join(DATA_ROOT, "manifest.json")

IMG = 224
TARGET_RADIUS = 0.45
FOV_Y = 0.6981            # 40°
FILL = 0.85
ELEV_DEG = 15.0
VIEW_AZIM_DEG = [0.0, 45.0]                 # 每个模型渲染两个视角
SPLIT_RATIO = (0.7, 0.15, 0.15)

N_GT = 32768              # GT / 评价点数（与预测点云同密度，避免密度偏差）
N_VIS = 8192              # 深度反投影可见点
N_IN = 2048               # 自适应采样后的输入点数（论文 3.3.3.2）
N_GAUSS = 32768           # 高斯点数（与评价点数一致，便于同口径比较）
N_COARSE_FACES = 4000     # 图卷积粗网格面数（GCN 规模控制）

# ---------- 训练 / 优化 ----------
TRAIN_EPOCHS = 60
BATCH = 8
LR = 1e-3
W_CD = 1.0
W_LAP = float(os.environ.get("CH3_W_LAP", 0.02))
W_NC = float(os.environ.get("CH3_W_NC", 0.03))
DEPTH_ITERS = 150         # 式(3-1) 深度—法线联合优化迭代
DEPTH_LR = 0.02
W_DEPTH_DATA = 1.0
W_DEPTH_NORMAL = 0.5
W_DEPTH_SMOOTH = 0.08

GAUSS_ITERS = 30          # 3.3.4 高斯优化迭代
GAUSS_LR = 0.001
W_GAUSS_RGB = 1.0
W_GAUSS_DEPTH = 0.5
W_GAUSS_NORMAL = 0.05
W_REPROJ = 0.1            # 式(3-7) 重投影一致性

F_SCORE_TAU = 0.01        # F-score@0.01（归一化单位）
SEEDS = [0, 1, 2, 3, 4]

# ---------- 深度先验 ----------
ZOE_MODEL = "Intel/zoedepth-nyu-kitti"
HF_ENDPOINT = "https://hf-mirror.com"


def ensure_dirs():
    for d in (DATA_ROOT, CACHE_DIR, os.path.join(DATA_ROOT, "runs")):
        os.makedirs(d, exist_ok=True)

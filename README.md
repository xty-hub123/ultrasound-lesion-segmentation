# 超声病灶分割：U-Net 与 Attention U-Net 对比研究

《深度学习与医学应用》小组作业 —— 路线二：**超声病灶分割**。

在乳腺超声（BUSI）与甲状腺超声（TN3K）两个数据集上，训练并评估
**U-Net** 与 **Attention U-Net** 两个 CNN 模型（2 模型 × 2 数据集 = 4 组实验）。

> PBL3（课程后续任务：单元 C Transformer 瓶颈；微单元 B 生成式增强）见
> [README_Transformer.md](README_Transformer.md)。

## 实验设计

| 项目 | 说明 |
|---|---|
| 任务 | 医学超声图像二值分割（病灶区域） |
| 模型 1 | U-Net（Ronneberger et al., MICCAI 2015），约 31.0M 参数 |
| 模型 2 | Attention U-Net（Oktay et al., 2018），约 31.4M 参数 |
| 数据集 1 | BUSI 乳腺超声，780 张（剔除 normal 类后 647 张参与分割实验） |
| 数据集 2 | TN3K 甲状腺结节超声，3493 张 |

**公平对比设计**：两个模型在 `src/models.py` 中共用完全相同的编码器/解码器
结构，唯一区别是 Attention U-Net 在 4 处跳跃连接上加入了 Attention Gate。

## 数据

### BUSI（乳腺超声）
- 来源：原论文 Al-Dhabyani et al., Data in Brief, 2020；本仓库使用 ModelScope
  镜像（`yurkie/busi`，即官方 `Dataset_BUSI_with_GT.zip`）。
- 结构：`data/BUSI/Dataset_BUSI_with_GT/{benign,malignant,normal}/`，
  每张图对应 `*_mask.png`（部分图有多张 mask，读取时取最大值合并）。
- **划分**：无官方划分。剔除 normal（无病灶，无法做二值分割评估），对
  benign/malignant 按类别分层 8:1:1（seed=42）→ 训练 517 / 验证 64 / 测试 66。

### TN3K（甲状腺结节超声）
- 来源：Gong et al., ISBI 2021（南方医科大学珠江医院）；本仓库使用
  HuggingFace `us-segmentator/us-segmentation-dataset` 的 TN3K 包（via hf-mirror）。
- 结构：`data/TN3K/ThyroidNodule-TN3K/{img,label}/`，图像已统一为 256×256；
  掩膜值分布 0~255（重采样导致），统一按 `>127` 二值化。
- **划分**：官方划分 训练 2303 / 验证 576 / 测试 614（`MainPatient/*.txt`）。

### 下载与准备

原始数据集 zip 约 196MB / 118MB，超过 GitHub 单文件限制，且属于第三方公开数据，
因此不直接托管在仓库中。运行脚本从公开镜像下载、校验 SHA256 并解压：

```bash
python3 src/download_data.py --dataset all
```

脚本会生成：

```
data/
├── downloads/
│   ├── Dataset_BUSI.zip          # 205,873,341 bytes
│   └── ThyroidNodule-TN3K.zip    # 123,272,953 bytes
├── BUSI/Dataset_BUSI_with_GT/{benign,malignant,normal}/
├── TN3K/ThyroidNodule-TN3K/{img,label,MainPatient}/
└── splits/                       # 已随仓库提供，无需重新生成
```

仅检查本地文件是否完整（不下载）：

```bash
python3 src/download_data.py --dataset all --check
```

SHA256：

```
Dataset_BUSI.zip        b2ce09f6063a31a73f628b6a6ee1245187cbaec225e93e563735691d68654de7
ThyroidNodule-TN3K.zip  8b077088b8a842f29f6143ae278d823122c78d066f86bb5fff0201541c94b5f3
```

数据使用请遵循原数据集条款：BUSI 见 Al-Dhabyani et al., Data in Brief 2020 与
ModelScope `yurkie/busi` 页面（页面标注 Apache-2.0）；TN3K 见 Gong et al., ISBI 2021
与 `haifangong/TRFE-Net-for-thyroid-nodule-segmentation` 项目页。

## 训练协议（两模型完全一致）

- 输入 256×256，ImageNet 归一化
- 数据增强（仅训练集）：水平翻转 / 旋转 ±25° / 缩放平移 / 亮度对比度
- 损失：BCEWithLogits + Soft Dice；优化器 Adam(lr=1e-3) + 余弦退火至 1e-5
- 150 epochs，早停 patience=30（监控验证集 Dice），batch 16，混合精度，seed=42

## 评价指标

Dice、IoU、敏感度 SE、特异度 SP、像素准确率 ACC、HD95（95% Hausdorff 距离，像素）。

## 目录结构

```
├── data/
│   ├── BUSI/            # 原始数据（解压自 Dataset_BUSI.zip）
│   ├── TN3K/
│   ├── downloads/       # 原始 zip
│   └── splits/          # 生成的划分文件（图像路径<TAB>掩膜路径[,...]）
├── src/
│   ├── download_data.py # 下载/校验/解压 BUSI 与 TN3K
│   ├── make_splits.py   # 生成划分文件
│   ├── dataset.py       # 数据集与增强
│   ├── models.py        # U-Net / Attention U-Net
│   ├── metrics.py       # 指标计算
│   ├── train.py         # 训练
│   ├── evaluate.py      # 评估与可视化
│   └── summarize.py     # 四组结果汇总（生成 comparison_table.md）
├── outputs/
│   ├── checkpoints/     # 最佳权重 {model}_{dataset}_best.pth
│   ├── logs/            # 训练日志 csv
│   ├── figures/         # 训练曲线、预测可视化
│   └── metrics/         # 逐图指标 csv + 汇总 json
└── run_all.sh           # 一键跑完 4 组实验
```

## 模型权重下载

4 组实验的最优权重（`*_best.pth`，原始 fp32，约 120MB/个）超出 GitHub 单文件
100MB 限制，未直接包含在仓库中，托管在本仓库的 Releases（标签 `v1.0-checkpoints`）：

| 模型 | 数据集 | 最佳 epoch | 验证集 Dice | 权重下载 |
|---|---|---|---|---|
| U-Net | BUSI | 66 | 0.7353 | [unet_busi_best.pth](https://github.com/xty-hub123/ultrasound-lesion-segmentation/releases/download/v1.0-checkpoints/unet_busi_best.pth) |
| Attention U-Net | BUSI | 93 | 0.7375 | [attunet_busi_best.pth](https://github.com/xty-hub123/ultrasound-lesion-segmentation/releases/download/v1.0-checkpoints/attunet_busi_best.pth) |
| U-Net | TN3K | 104 | 0.7903 | [unet_tn3k_best.pth](https://github.com/xty-hub123/ultrasound-lesion-segmentation/releases/download/v1.0-checkpoints/unet_tn3k_best.pth) |
| Attention U-Net | TN3K | 105 | 0.7887 | [attunet_tn3k_best.pth](https://github.com/xty-hub123/ultrasound-lesion-segmentation/releases/download/v1.0-checkpoints/attunet_tn3k_best.pth) |

SHA256 校验和见 [SHA256SUMS.txt](https://github.com/xty-hub123/ultrasound-lesion-segmentation/releases/download/v1.0-checkpoints/SHA256SUMS.txt)（校验：`sha256sum -c SHA256SUMS.txt`）。
下载后放入 `outputs/checkpoints/` 即可直接评估：

```bash
python3 src/evaluate.py --checkpoint outputs/checkpoints/attunet_busi_best.pth --split test
```

## 运行步骤

```bash
# 0) 下载并解压数据（首次运行）
python3 src/download_data.py --dataset all

# 1) 生成划分（已执行过, 可跳过）
python3 src/make_splits.py

# 2) 单组实验
python3 src/train.py --dataset busi --model unet
python3 src/evaluate.py --checkpoint outputs/checkpoints/unet_busi_best.pth

# 3) 汇总四组结果 → outputs/metrics/comparison_table.md
python3 src/summarize.py

# 4) 或一键跑完 4 组（后台运行）
nohup bash run_all.sh > outputs/logs/run_all.log 2>&1 &
tail -f outputs/logs/run_all.log   # 查看进度
```

## 环境

- Python 3.10（conda env `deepcre_tpm`），PyTorch 2.5.1+cu121，GPU RTX 3070 (8GB)
- 依赖：`albumentations==2.0.8`、`Pillow`、`scipy`、`numpy<2`、`tqdm`、`matplotlib`
- 注：环境中 numpy 已固定为 1.26.4（兼容原有 tensorflow 2.15），安装依赖时勿升级 numpy。

## 结果（2026-10-09 完成）

四组实验在各自测试集上的最终结果（均值±标准差，详见 `outputs/metrics/comparison_table.md` 与 `docs/课程设计报告.md` 第 5 节）：

| 数据集 | 模型 | Dice | IoU | SE | SP | ACC | HD95 |
|---|---|---|---|---|---|---|---|
| BUSI | U-Net | 0.7490±0.2287 | 0.6428±0.2495 | 0.7652±0.2711 | 0.9802±0.0345 | 0.9566±0.0518 | **39.14**±38.71 |
| BUSI | Attention U-Net | **0.7564**±0.2443 | **0.6563**±0.2527 | **0.7726**±0.2713 | **0.9822**±0.0363 | **0.9575**±0.0553 | 41.63±57.59 |
| TN3K | U-Net | 0.8138±0.2094 | 0.7252±0.2263 | 0.8432±0.2257 | 0.9856±0.0233 | 0.9690±0.0423 | 31.88±55.75 |
| TN3K | Attention U-Net | **0.8217**±0.2071 | **0.7357**±0.2226 | **0.8441**±0.2244 | **0.9861**±0.0219 | **0.9703**±0.0411 | **31.05**±56.79 |

**主要结论**：Attention U-Net 在两个数据集上 Dice 均小幅提升（BUSI +0.0074、TN3K +0.0079，相对约 +1%），逐图看涨跌互现（TN3K 614 张中 235 涨、205 跌）；TN3K 整体优于 BUSI（数据量 4.5 倍、结节形态更规整）；HD95 在 TN3K 上更优、BUSI 上略差。

**参考基线（文献值，划分可能不同，仅作参照）**：
- BUSI：SOTA 级 Dice ≈ 80%（DCCE-UNet 79.85%；UESA-Net 73.44%）
- TN3K：SOTA 级 Dice ≈ 89%~91%（DCCE-UNet 89.29%；UESA-Net 91.39%）

---

# PBL3：Transformer 瓶颈单元（追加实验）

本部分对应课程后续任务“单元 C：Transformer”，复用前期超声分割数据与 CNN 基线，
只引入 **Transformer Encoder** 一类新模型，回答一个具体问题。

## 核心问题与假设

**问题**：在相同数据、划分、随机种子与训练预算下，把 Transformer Encoder 作为
U-Net 1/16 瓶颈的残差分支，能否稳定提升超声病灶分割？收益来自全局注意力本身，
还是仅仅来自参数增加？在什么数据量/病灶大小条件下有效？代价多大？

**假设**：
- H1：数据量更大的 TN3K 上收益更明显；BUSI（517 张训练）上可能持平或退化。
- H2：收益不能只归因于参数增加；参数匹配的卷积瓶颈对照应明显弱于 Transformer。
- H3：1/16 瓶颈把图像压缩为 16×16=256 个 token，小结节只占少数 token，存在
  “token 稀释”；小病灶的 ΔDice 可能更低，甚至退化。

## 与前期工作的衔接

- 数据与划分完全复用：`data/splits/{busi,tn3k}_{train,val,test}.txt`，seed=42。
- 训练协议完全一致：256×256、ImageNet 归一化、BCEWithLogits + Soft Dice、
  Adam(1e-3) + 余弦退火、150 epochs、早停 patience=30、batch 16、AMP。
- CNN 基线直接复用前期结果：U-Net（BUSI Dice 0.7490 / TN3K 0.8138）、
  Attention U-Net（0.7564 / 0.8217）。
- 公平性：T-UNet 的编码器、解码器、跳跃连接与 U-Net 完全相同，唯一改动是
  1/16 瓶颈的 Transformer 残差分支。

## 模型改动

`src/models.py` 新增：

- `TransformerBottleneck`：1×1 投影到 `d_model=256` → 展平为 16×16=256 个 token
  → 固定 2D 正弦位置编码 → 2 层 Pre-LN Transformer Encoder（4 头自注意力，
  FFN 512，dropout 0.1）→ 投影回 1024 通道 → **残差相加** `x + Transformer(x)`。
- `ConvCapacityBottleneck`：参数匹配的 `1×1 → 3×3 → 1×1` 残差卷积对照，
  dropout 与 Transformer 分支一致（0.1），用于区分“全局注意力”与
  “单纯增加参数/深度”的贡献。
- 参数量：U-Net 31.04M；T-UNet 32.62M（+1.58M）；卷积容量对照 32.63M
  （+1.59M，与 T-UNet 相差 <1%）。

## 实验矩阵

| 标签 | 数据集 | 模型 | 说明 |
|---|---|---|---|
| `tunet_busi` | BUSI | T-UNet | 主实验：小数据条件 |
| `tunet_tn3k` | TN3K | T-UNet | 主实验：较大数据条件 |
| `tunet1l_tn3k` | TN3K | T-UNet 1 层 | 深度消融 |
| `tunet4l_tn3k` | TN3K | T-UNet 4 层 | 深度消融 |
| `tunetnopos_tn3k` | TN3K | T-UNet 无位置编码 | 位置编码消融 |
| `convcap_tn3k` | TN3K | 卷积容量对照 | 排除“参数增加”解释 |

所有新模型均从头训练，不使用预训练权重，避免“结构 vs 预训练”混淆。

## 运行与复现

```bash
# 推荐：自动选择本机 deepcre_tpm 环境；也可显式指定 PYTHON
PYTHON=/home/xiatianyu/miniforge3/envs/deepcre_tpm/bin/python \
  bash run_transformer.sh
```

单组命令示例：

```bash
python src/train.py --dataset tn3k --model tunet --tag tunet_tn3k
python src/train.py --dataset tn3k --model tunet --tf-layers 1 --tag tunet1l_tn3k
python src/train.py --dataset tn3k --model tunet --tf-layers 4 --tag tunet4l_tn3k
python src/train.py --dataset tn3k --model tunet --no-pos-enc --tag tunetnopos_tn3k
python src/train.py --dataset tn3k --model convcap --tag convcap_tn3k
python src/evaluate.py --checkpoint outputs/checkpoints/tunet_tn3k_best.pth
python src/summarize_transformer.py
python src/make_figures_transformer.py
python src/analyze_transformer.py
```

输出：

```
outputs/checkpoints/{tag}_best.pth     # 权重（含完整 args，评估时可重建模型）
outputs/logs/{tag}.csv                 # 逐 epoch 日志
outputs/metrics/{tag}_test_summary.json
outputs/metrics/{tag}_test_per_image.csv
outputs/metrics/transformer_comparison_table.md
outputs/metrics/transformer_comparison.json
outputs/metrics/transformer_analysis.json
outputs/figures/transformer_*.png
```

## 深入分析

- **主结果**：Dice / IoU / HD95 / SE / SP / ACC；参数量、训练时间、单图推理时间。
- **配对统计**：逐图 ΔDice 的 Wilcoxon 符号秩检验；提升/退化图像计数。
- **分组分析**：按病灶面积占比（<1%、1–10%、≥10%）分组，比较 ΔDice。
- **token 稀释**：统计每个病灶在 16×16 网格中占用的 token 数，计算其与 ΔDice 的
  Spearman 相关。
- **注意力可视化**：展示瓶颈层平均注意力在 16×16 空间上的分布，并叠加原图。
- **典型案例**：提升最多、退化最多、接近中位的测试图像，对比 U-Net/T-UNet 预测。
- **消融**：1 层 vs 2 层 vs 4 层、有无位置编码、参数匹配卷积对照。

## 微单元（M1）

生成式数据增强的 1 页文献+方案分析见
[`docs/微单元_生成式数据增强方案.md`](docs/微单元_生成式数据增强方案.md)。

## 新增文件

```
src/summarize_transformer.py     # 指标/参数量/训练时间汇总
src/make_figures_transformer.py  # 架构、主结果、消融、训练曲线
src/analyze_transformer.py       # 配对统计、分组、注意力图、成本
run_transformer.sh               # 6 组训练 + 评估 + 汇总 + 分析
docs/微单元_生成式数据增强方案.md
```


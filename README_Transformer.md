# PBL3：Transformer 瓶颈单元 + 生成式增强微单元

本目录在前期 **U-Net / Attention U-Net 超声分割** 基线上，完成《深度学习与医学应用》
课程后续任务：

- **主单元 C（Transformer）**：只在 U-Net 的 1/16 瓶颈插入 2 层 Transformer Encoder 残差分支，
  其余结构、数据、划分、seed 与训练预算完全不变。
- **微单元 B（生成式增强）**：训练 mask-conditioned VAE，合成图像-掩膜对，做 5 组下游对照 × 3 seeds，
  并完成最近邻泄漏审计。

主问题：**相同数据、划分、seed 与训练预算下，把全局自注意力引入 U-Net 瓶颈是否值得？**
结论：收益是条件的；TN3K 小涨，BUSI 均值受少数病例驱动；代价约 +5% 参数与额外延迟。

## 1. 环境

```bash
conda create -n deepcre_tpm python=3.10 -y
conda activate deepcre_tpm
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install albumentations==2.0.8 numpy==1.26.4 scipy matplotlib tqdm python-docx python-pptx
```

- 参考硬件：RTX 3070 8GB
- 关键依赖：`torch 2.5.1+cu121`、`albumentations 2.0.8`、`numpy 1.26.4`、`scipy`
- `numpy` 不要升级到 2.x（环境中的 tensorflow 依赖 numpy<2）

## 2. 数据

数据不随仓库提供（体积与许可原因），按前期 README 的说明准备：

```bash
python3 src/download_data.py --dataset all
```

数据目录：

```
data/
├── BUSI/Dataset_BUSI_with_GT/{benign,malignant,normal}/
├── TN3K/ThyroidNodule-TN3K/{img,label,MainPatient}/
└── splits/        # 已随仓库提供：busi_{train,val,test}.txt, tn3k_{train,val,test}.txt
```

- BUSI：剔除 normal 后 647 张，分层 8:1:1（seed=42）→ 517 / 64 / 66
- TN3K：3493 张，官方划分 → 2303 / 576 / 614
- 所有实验沿用同一套 split，不再重新划分

## 3. 复现主单元（6 组实验）

```bash
# 查看哪些已完成、哪些待跑（不启动训练）
bash resume_transformer.sh --dry-run

# 实际续跑：只补缺失的训练与评估
bash resume_transformer.sh

# 或从头一键跑 6 组
bash run_transformer.sh
```

实验矩阵：

| 标签 | 数据集 | 模型 | 目的 |
|---|---|---|---|
| `tunet_busi` | BUSI | T-UNet | 小数据条件 |
| `tunet_tn3k` | TN3K | T-UNet | 较大数据条件 |
| `tunet1l_tn3k` | TN3K | T-UNet 1 层 | 深度消融 |
| `tunet4l_tn3k` | TN3K | T-UNet 4 层 | 深度消融 |
| `tunetnopos_tn3k` | TN3K | 无位置编码 | 位置编码消融 |
| `convcap_tn3k` | TN3K | 卷积容量对照 | 排除“只是参数变多” |

输出：

```
outputs/
├── checkpoints/{tag}_best.pth      # 权重（不随仓库提供，需重训）
├── logs/{tag}.csv                  # 逐 epoch 训练日志
├── metrics/{tag}_test_summary.json # 测试集汇总
├── metrics/{tag}_test_per_image.csv
└── figures/transformer_*.png       # 结构、主结果、消融、曲线、注意力
```

测试结果（seed=42）：

| 数据集 | 模型 | Dice | HD95 |
|---|---|---|---|
| BUSI | U-Net | 0.7490 | 39.14 |
| BUSI | Attention U-Net | 0.7564 | 41.63 |
| BUSI | T-UNet | 0.7822 | 33.14 |
| TN3K | U-Net | 0.8138 | 31.88 |
| TN3K | Attention U-Net | 0.8217 | 31.05 |
| TN3K | T-UNet | 0.8325 | 20.42 |

TN3K 消融：1 层 0.8393、4 层 0.6996、无位置编码 0.8127、卷积容量对照 0.8253。
结论：不是越深越好；注意力有独立贡献，但幅度有限。

## 4. 复现微单元（生成式增强）

```bash
bash run_micro_experiment.sh
```

脚本会依次完成：

1. 训练 mask-conditioned VAE（只用 BUSI 训练集 517 对）
2. 生成 `data/BUSI_synth/synth517` 与 `synth1034`（合成数据不随仓库提供）
3. 生成 5 组下游 split（`data/splits/micro_*.txt`）
4. 训练 + 评估 5 组条件 × 3 seeds（42/43/44）
5. 汇总并输出对比图

微单元结果（真实测试集，3 seeds）：

| 条件 | Dice | ΔDice vs 真实×2 |
|---|---|---|
| 真实数据（基线） | 0.6982±0.0157 | — |
| 真实×2 重复采样 | 0.7461±0.0099 | — |
| 真实+合成 517 | 0.7072±0.0262 | -0.0389 |
| 真实+合成 1034 | 0.7328±0.0210 | -0.0133 |
| 仅合成 517 | 0.3203±0.0476 | -0.4258 |

VAE 验证集重建 SSIM 0.359、PSNR 15.45 dB；合成图到测试集最近邻 SSIM 最大 0.483，
未发现复制测试样本。结论：VAE 样本偏模糊，没有超过“多看几遍真实数据”。

输出：

```
outputs/micro/
├── checkpoints/          # VAE + 15 个下游权重（不随仓库提供）
├── logs/                 # 逐 epoch CSV，以及逐 run 训练日志
├── metrics/vae_audit.json
├── metrics/micro_comparison.json / .md
└── figures/vae_*.png, micro_*.png
```

## 5. 报告与 PPT

```bash
bash finalize_deliverables.sh
```

会重新生成：

- `docs/Transformer瓶颈单元实验报告.docx/.pdf`
- `docs/Transformer瓶颈单元汇报.pptx/.pdf`
- `docs/微单元_生成式数据增强方案.docx/.pdf`
- `docs/Transformer模型结构图.png/.pdf/.svg`

依赖：

- `soffice`（LibreOffice）用于 DOCX/PPTX → PDF
- PPT 构建需要 `~/.claude/skills/academic-ppt-master/scripts/svg_to_pptx.py`
  与自备的 `南医大PPT模板.pptx`（校内模板，不随仓库提供；放在仓库根目录）
- 如果只想重建报告和微单元文档，可单独运行：
  ```bash
  python src/make_report_transformer.py
  python src/make_micro_unit_doc.py
  soffice --headless --convert-to pdf --outdir docs docs/Transformer瓶颈单元实验报告.docx
  soffice --headless --convert-to pdf --outdir docs docs/微单元_生成式数据增强方案.docx
  ```

## 6. 目录结构

```
src/
├── dataset.py, models.py, metrics.py, train.py, evaluate.py   # 前期基线 + T-UNet/卷积对照
├── make_splits.py, download_data.py, summarize.py             # 数据与基线
├── summarize_transformer.py, make_figures_transformer.py      # 主单元汇总/图表
├── analyze_transformer.py, make_report_transformer.py         # 配对统计/注意力/报告
├── micro_vae.py, make_micro_splits.py, summarize_micro.py     # 微单元
├── make_micro_unit_doc.py, make_architecture_figure.py        # 文档/结构图
└── ...

run_transformer.sh / resume_transformer.sh      # 主单元一键/续跑
run_micro_experiment.sh                         # 微单元一键
finalize_deliverables.sh                        # 报告/PPT 收尾
transformer_ppt/                                # PPT 源工程（可编辑 SVG → PPTX）
docs/                                           # 报告、PPT、微单元文档、结构图
data/splits/                                    # 固定划分（随仓库提供）
```

## 7. 说明与限制

- 数据集、训练权重、合成图像体积较大，不随仓库提供；按上面的命令重训即可。
- 主单元为 **单 seed（42）**；微单元为 3 seeds。
- 主单元未使用预训练权重；瓶颈固定为 16×16 token。
- BUSI 测试集仅 66 张且缺少患者级元数据，结论应视为探索性证据。
- 主单元与微单元的绝对 Dice 不可直接比较：微单元下游使用轻量 U-Net（base=32）。

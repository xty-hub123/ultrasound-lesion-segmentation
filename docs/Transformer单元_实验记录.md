# Transformer 瓶颈单元实验记录

## 1. 环境

| 项目 | 配置 |
|---|---|
| 系统 | Linux 5.15 |
| Python | 3.10（conda env `deepcre_tpm`） |
| PyTorch | 2.5.1+cu121 |
| GPU | NVIDIA RTX 3070 8GB |
| 关键依赖 | albumentations 2.0.8、numpy 1.26.4、scipy 1.15.3、pandas 2.3.3 |
| 随机种子 | 42 |

启动前自检：

```bash
python -c "import torch, albumentations; print(torch.__version__)"
```

注意：本机 base 环境的 `python3` 是 3.12，albumentations 与 pydantic 存在冲突；
必须使用 `deepcre_tpm` 环境，或显式设置 `PYTHON=/home/xiatianyu/miniforge3/envs/deepcre_tpm/bin/python`。

## 2. 数据与划分

- BUSI：`data/splits/busi_{train,val,test}.txt`，517/64/66，seed=42，剔除 normal。
- TN3K：`data/splits/tn3k_{train,val,test}.txt`，2303/576/614，官方 MainPatient 划分。
- 输入 256×256，ImageNet 归一化；训练集增强：水平翻转、旋转 ±25°、缩放平移、亮度对比度。
- 掩膜规则：BUSI 多掩膜取逐像素最大值；TN3K 按 >127 二值化。

## 3. 模型配置

- U-Net 基线：31.04M 参数。
- T-UNet：在 1/16 瓶颈增加 Transformer Encoder 残差分支；d_model=256，4 头，2 层，FFN 512，dropout 0.1，固定 2D 正弦位置编码；总参数 32.62M（+1.58M）。
- 卷积容量对照：2 个 1×1→3×3→1×1 残差块，mid=204；总参数 32.63M（+1.59M）。
- 残差形式：`x + Transformer(x)`；输出投影小方差初始化（std=0.02），无门控。

## 4. 训练协议

- 损失：BCEWithLogits + Soft Dice。
- 优化器：Adam(lr=1e-3)，余弦退火至 1e-5。
- 150 epochs，早停 patience=30（验证集 Dice），batch 16，AMP。
- 所有模型从头训练，不使用预训练权重。

## 5. 实验标签与命令

| 标签 | 数据集 | 模型 | 命令 |
|---|---|---|---|
| `tunet_busi` | BUSI | T-UNet | `python src/train.py --dataset busi --model tunet --tag tunet_busi` |
| `tunet_tn3k` | TN3K | T-UNet | `python src/train.py --dataset tn3k --model tunet --tag tunet_tn3k` |
| `tunet1l_tn3k` | TN3K | T-UNet 1 层 | `python src/train.py --dataset tn3k --model tunet --tf-layers 1 --tag tunet1l_tn3k` |
| `tunet4l_tn3k` | TN3K | T-UNet 4 层 | `python src/train.py --dataset tn3k --model tunet --tf-layers 4 --tag tunet4l_tn3k` |
| `tunetnopos_tn3k` | TN3K | 无位置编码 | `python src/train.py --dataset tn3k --model tunet --no-pos-enc --tag tunetnopos_tn3k` |
| `convcap_tn3k` | TN3K | 卷积容量对照 | `python src/train.py --dataset tn3k --model convcap --tag convcap_tn3k` |

一键运行：

```bash
PYTHON=/home/xiatianyu/miniforge3/envs/deepcre_tpm/bin/python bash run_transformer.sh
```

运行日志：`outputs/logs/run_transformer_nohup.log`（含 tqdm 进度）与
`outputs/logs/run_transformer.log`；逐 epoch 指标在 `outputs/logs/{tag}.csv`。

## 6. 评估与分析

```bash
python src/evaluate.py --checkpoint outputs/checkpoints/{tag}_best.pth
python src/summarize_transformer.py
python src/make_figures_transformer.py
python src/analyze_transformer.py
```

产物：

- `outputs/metrics/transformer_comparison_table.md` / `.json`
- `outputs/metrics/transformer_analysis.json`
- `outputs/figures/transformer_architecture.png`
- `outputs/figures/transformer_main_results.png`
- `outputs/figures/transformer_ablation.png`
- `outputs/figures/transformer_training_curves.png`
- `outputs/figures/transformer_ablation_curves.png`
- `outputs/figures/transformer_delta_vs_area_{busi,tn3k}.png`
- `outputs/figures/transformer_grouped_delta.png`
- `outputs/figures/transformer_attention_{busi,tn3k}.png`

## 7. 结果状态

待 6 组实验完成后，由 `summarize_transformer.py` 自动填入以下文件：

- `outputs/metrics/transformer_comparison_table.md`
- `outputs/metrics/transformer_analysis.json`

最终报告：`docs/Transformer瓶颈单元实验报告.docx`（由 `src/make_report_transformer.py` 生成）。

## 8. 复现注意事项

1. 数据需先下载并解压到 `data/`；划分文件已随仓库提供。
2. 必须使用 `deepcre_tpm` 环境，避免 base Python 的 albumentations/pydantic 冲突。
3. 训练脚本保存完整 `args`，评估脚本按 `args` 重建模型；修改默认超参时请同时更新 `run_transformer.sh` 与 README。
4. 所有结果只对应 seed=42 的单次运行；报告中已把“单 seed”列为局限。
5. 注意力图是瓶颈 token 的平均注意力强度，不是因果显著性；解释时避免过度推断。

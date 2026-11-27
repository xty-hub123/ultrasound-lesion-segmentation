# 断点续跑与待执行任务

> 最后更新：2026-11-18 下午（主实验 + 微单元实验 + 成员名单全部完成）

## 当前快照（已全部完成）

| 组 | 标签 | 训练 | 评估 | 验证集最佳 Dice | 测试集 Dice |
|---|---|---|---|---|---|
| BUSI 主实验 | `tunet_busi` | 完成（142 轮，epoch 112） | 完成 | 0.7720 | 0.7822 |
| TN3K 主实验 | `tunet_tn3k` | 完成（102 轮，epoch 72） | 完成 | 0.8066 | 0.8325 |
| TN3K 1 层消融 | `tunet1l_tn3k` | 完成（150 轮，epoch 133） | 完成 | **0.8166** | **0.8393** |
| TN3K 4 层消融 | `tunet4l_tn3k` | 完成（39 轮早停，epoch 9） | 完成 | 0.6871 | 0.6996 |
| TN3K 无位置编码 | `tunetnopos_tn3k` | 完成（150 轮，epoch 142） | 完成 | 0.7906 | 0.8127 |
| TN3K 卷积容量对照 | `convcap_tn3k` | 完成（140 轮，epoch 110） | 完成 | 0.8098 | 0.8253 |

- 训练/评估已于 2026-11-18 00:38 前全部结束；`watch_and_finalize.sh` 已自动跑完 `finalize_deliverables.sh`（00:40–00:42），无报错。
- 本次会话已确认无遗留训练进程；`resume_transformer.sh --dry-run` 显示 6 组 train/eval 全 done。
- 交付物：报告 11 页 PDF、PPT 12 页（全部含演讲备注）、微单元 1 页 PDF。

## 接下来的任务

- [x] `tunetnopos_tn3k` 训练收尾
- [x] `convcap_tn3k` 训练
- [x] 6 组新实验统一测试集评估（`outputs/metrics/{tag}_test_summary.json`）
- [x] `summarize_transformer.py` 生成主表/消融表
- [x] `make_figures_transformer.py` 生成架构、主结果、消融、曲线图
- [x] `analyze_transformer.py` 生成配对统计、分组、注意力图、成本
- [x] `make_report_transformer.py` 生成实验报告 DOCX/PDF
- [x] PPT 构建：SVG → 可编辑 PPTX → 南医大模板合并 → 演讲备注 → PDF
- [x] 把报告/PPT 中的“小组成员/分工”占位符替换为实际名单
  - 小组成员：夏天宇、潘冉、孟凡淇、郭煜、王翰
  - 分工：夏天宇（主单元核心/主实验）、潘冉（消融与统计）、孟凡淇（数据与基线）、郭煜（微单元）、王翰（报告/PPT/答辩）
  - 已更新报告封面、表 8、PPT 封面与末页、微单元文档；交付物已重新生成

## 一键恢复

### 情况 A：训练进程还在跑

什么都不用做。等待即可；`watch_and_finalize.sh` 会在 6 组评估完成后自动生成报告/PPT。

检查进度：

```bash
bash resume_transformer.sh --dry-run     # 只查看完成状态，不启动训练
tail -f outputs/logs/run_transformer_nohup.log
tail -f outputs/logs/watch_finalize.log
```

### 情况 B：会话结束/训练被中断

先确认没有重复的训练进程，再运行：

```bash
# 1) 查看哪些已完成、哪些待跑（不会启动训练）
bash resume_transformer.sh --dry-run

# 2) 实际续跑：只补缺失的训练与评估，最后自动生成报告/PPT
bash resume_transformer.sh
```

续跑判定规则：

- **训练完成** = `outputs/logs/{tag}.csv` 且 `outputs/checkpoints/{tag}_best.pth` 都存在。
- 只有 checkpoint 没有 CSV，说明训练被中断；续跑会从该组重新训练（旧 checkpoint 会被覆盖）。
- **评估完成** = `outputs/metrics/{tag}_test_summary.json` 存在。

### 情况 C：训练和评估都完成，只想重生成报告/PPT

```bash
bash finalize_deliverables.sh
```

## 最终交付物

```
docs/Transformer瓶颈单元实验报告.docx / .pdf
docs/Transformer瓶颈单元汇报.pptx / .pdf
docs/微单元_生成式数据增强方案.docx / .pdf
README.md
RESUME.md
src/summarize_transformer.py
src/make_figures_transformer.py
src/analyze_transformer.py
src/make_report_transformer.py
src/micro_vae.py
src/make_micro_splits.py
src/summarize_micro.py
src/make_micro_unit_doc.py
run_transformer.sh
resume_transformer.sh
run_micro_experiment.sh
finalize_deliverables.sh
outputs/micro/（微单元全部结果、图与审计）
```

## 注意事项

1. **不要同时跑两个训练进程**：RTX 3070 只有 8GB，两个 TN3K 训练会 OOM。
2. 训练 CSV 是“完成标记”；不要手动创建空的 `outputs/logs/{tag}.csv`。
3. `tunet_busi_test_summary.json` 目前来自 CPU 预评估；正式评估会覆盖为 GPU 结果。
4. 报告/PPT 自动生成前，需要 6 个 `{tag}_test_summary.json` 全部存在。
5. 单 seed 是本实验的已知局限，报告中已写明；补多种子属于后续工作。

## 目前已确认的关键结果

- BUSI：T-UNet 测试 Dice **0.7822** vs U-Net **0.7490**（Δ+0.0332），HD95 33.14 vs 39.14；但逐图中位 Δ 仅 +0.0074、Wilcoxon p=0.0711，均值受部分病例驱动（配对统计见 `transformer_analysis.json`）。
- TN3K：T-UNet 测试 Dice **0.8325** vs U-Net **0.8138**（Δ+0.0187），HD95 20.42 vs 31.88；逐图中位 Δ +0.0042、Wilcoxon p=0.00028（显著）。
- TN3K 深度消融：2 层 0.8325；1 层 **0.8393**；4 层仅 0.6996（39 轮早停）——“不是越深越好”，是报告重点之一。
- TN3K 机制对照：无位置编码 0.8127（Δ−0.0012，与主模型接近）；参数匹配的卷积容量对照 0.8253（低于 T-UNet 0.8325）→ 支持“增益有一部分来自注意力而非单纯参数”。
- 以上数字均已写入报告/PPT；单 seed 为已知局限。
- **PPT 叙事改版（2026-11-18）**: 12 页改成事件线——“任务定位（复用前期数据+CNN 基线）→ 研究问题（一个条件句+3 个假设）→ 我们只改了什么 → 我们实际怎么跑（6 组、同协议、可复现）→ 主结果 → 深入分析①（参数匹配对照）→ 深入分析②（逐图配对）→ 深入分析②续（token 分辨率）→ 代价与边界 → 微单元 → 结论/复现/分工”；每页标题用“我们…”，P2/P5/P7/P12 右上角标注对应评分项；12 页演讲备注同步重写；`docs/Transformer单元_PPT大纲.md` 已同步更新。
- **PPT P4 结构图修正（2026-11-18）**: 原向量图解码器箭头头部方向反了（线向上、头向下）；已改为解码器箭头朝上、跳跃连接箭头朝右。另生成独立图片 `docs/Transformer模型结构图.png/.pdf/.svg`（源脚本 `src/make_architecture_figure.py`，副本 `outputs/figures/transformer_architecture_fixed.png`）。

## 微单元实验：生成式数据增强（2026-11-18 完成）

- 目的：回答 BUSI 数据侧瓶颈，不满足于“1 页文献+方案”，实际跑通 mask-conditioned VAE + 下游 5 组对照 × 3 seeds。
- 代码：`src/micro_vae.py`（VAE 训练/生成/审计）、`src/make_micro_splits.py`、`src/summarize_micro.py`、`run_micro_experiment.sh`；`src/train.py` 新增 `--train-split/--val-split`。
- 产物：`outputs/micro/`（VAE 权重与日志、合成数据 `data/BUSI_synth/{synth517,synth1034}/`、5 组 split、15 个下游 checkpoint/日志、`micro_comparison.json`/`table.md`、6 张图）。
- 审计：VAE 验证重建 SSIM 0.359、PSNR 15.45 dB；合成图到测试集最近邻 SSIM 最大 0.483，未发现复制。
- 结果（真实测试集，3 seeds）：
  - 真实基线 0.6982±0.0157
  - 真实×2 重复采样 **0.7461±0.0099**（Δ+0.0479，p=0.0008，3/3 种子为正）
  - 真实+合成 517 0.7072±0.0262（相对重复 −0.0389，p=0.0053，0/3 为正）
  - 真实+合成 1034 0.7328±0.0210（相对重复 −0.0133，p=0.8706，1/3 为正）
  - 仅合成 517 0.3203±0.0476（相对重复 −0.4258）
- 结论：本小样本设定下，增加真实样本暴露（重复采样）有效；VAE 合成样本偏模糊，没有超过“多看几遍真实数据”，1:1 混合反而稀释真实数据。结论如实写成负结果，并列入局限。
- 交付物已更新：`docs/微单元_生成式数据增强方案.docx/.pdf`（2 页，含表 1/图 1/图 2）、主报告第 6 节（表 7/图 9）、PPT 第 11 页与演讲备注。`finalize_deliverables.sh` 已加入微单元汇总与文档生成。
- 复现：`bash run_micro_experiment.sh`（幂等，已完成项自动跳过）；只想重生成汇总图：`python src/summarize_micro.py`；重生成全部交付物：`bash finalize_deliverables.sh`。

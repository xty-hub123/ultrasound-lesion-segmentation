# -*- coding: utf-8 -*-
"""Add speaker notes to the merged deck (event-driven narrative)."""
import json
import sys
from pathlib import Path

from pptx import Presentation

import data as D

ROOT = Path(__file__).resolve().parent.parent
MICRO_PATH = ROOT / "outputs" / "micro" / "metrics" / "micro_comparison.json"


def micro_note():
    try:
        d = json.loads(MICRO_PATH.read_text(encoding="utf-8"))
        c = d["conditions"]
        p = d["paired_delta_dice"]
        rep_gain = c["real_repeat2"]["dice"]["mean"] - c["real"]["dice"]["mean"]
        d517 = p["real_synth517"]["vs_repeat2"]["pooled_mean_delta"]
        d1034 = p["real_synth1034"]["vs_repeat2"]["pooled_mean_delta"]
        p1034 = p["real_synth1034"]["vs_repeat2"]["wilcoxon_p"]
        s_only = c["synth517"]["dice"]["mean"]
        return (
            f"微单元我们选了单元 B。我们训练 mask-conditioned VAE，生成 517/1034 两档合成对，"
            f"下游做 5 组对照 × 3 seeds，关键是“真实×2 重复采样”控制。"
            f"结果是：重复采样把 Dice 提高 {rep_gain:+.4f}；真实+合成 517 相对重复 {d517:+.4f}；"
            f"真实+合成 1034 为 {d1034:+.4f}（p={p1034:.3f}），没有超过重复采样；仅合成只有 {s_only:.4f}。"
            "泄漏审计中合成图到测试集最近邻 SSIM 最大 0.483，没有复制。"
            "结论：VAE 样本偏模糊，数据侧也没有免费午餐。"
        )
    except Exception:
        return (
            "微单元转向数据侧：mask-conditioned VAE 合成图像-掩膜对，关键对照是“真实+等量重复采样”，"
            "并做最近邻泄漏审计。它和主单元一起回答 BUSI 小样本瓶颈在结构还是数据。"
        )


def tn3k_rho():
    try:
        return D.S_TN3K.get("spearman_token_rho", 0)
    except Exception:
        return 0


NOTES = [
    "我们组这次不换数据集、不换任务，只回答一个问题：在相同数据、划分、seed 和训练预算下，把 Transformer Encoder 放进 U-Net 的 1/16 瓶颈，是否值得。下面按“我们有什么、改了什么、怎么跑、看到了什么、为什么、代价”讲。",
    "先交代起点。前期我们已经在 BUSI 和 TN3K 上完成了 U-Net 和 Attention U-Net 四组基线，用同一划分、同一协议、seed=42，这些结果直接复用。为什么选单元 C？因为基线错误集中在 TN3K 小目标漏检和 BUSI 边界不规则；我们想检验全局注意力能否对准这些错误。所以本次不改数据集、不重跑基线，只改瓶颈这一处。",
    "我们把任务压成一个条件句，并预先写下三个假设：H1 数据量条件，H2 参数还是注意力，H3 token 稀释。也写下判定规则：只有对照或消融支持时才认为假设成立，否则如实报告负结果。",
    "具体只改一处：在 1/16 瓶颈加一个 2 层 Transformer Encoder 残差分支，16×16=256 个 token，参数 +1.58M，约 +5%。编码器、解码器、跳跃连接完全不动。为了排除“只是参数变多”，我们又做了参数匹配的卷积瓶颈对照。",
    "我们实际跑了 6 组新实验：2 组主实验 + 4 组 TN3K 消融。数据、损失、优化器、早停、batch、seed 全部沿用基线；所有新模型从头训练，不用预训练。6 组全部完成训练和测试评估，权重、日志、指标都在仓库里，一条命令可以重跑。",
    f"先看主结果。TN3K 上 T-UNet 比 U-Net 高 {D.delta_tn3k:+.4f}，HD95 从 31.9 降到 20.4；BUSI 均值高 {D.delta_busi:+.4f}，但中位只有 +0.0074，p=0.071。所以第一句话是：收益是条件的，不是必然的。接下来我们拆两件事：增益从哪来，对谁有效。",
    f"第一个深入分析：增益是注意力还是参数？我们做了参数匹配卷积对照，参数量相差不到 1%。结果是卷积对照 {D.CAP_TN3K['dice']:.4f}，T-UNet {D.TUNET_TN3K['dice']:.4f}，差 {D.CAP_DIFF:+.4f}，H2 支持但幅度有限。深度也不是越深越好：1 层 {D.ONE_L['dice']:.4f}，4 层只有 {D.FOUR_L['dice']:.4f}；无位置编码 {D.NO_POS['dice']:.4f}，和主模型接近。结论：注意力有独立贡献，但不是万能；4 层会过拟合或难训练。",
    f"第二个深入分析：逐图核对。BUSI {D.S_BUSI.get('improved_002', 0)} 涨 {D.S_BUSI.get('degraded_002', 0)} 跌，中位 +0.0074，p=0.071，均值确实被少数病例撑起来；TN3K {D.S_TN3K.get('improved_002', 0)} 涨 {D.S_TN3K.get('degraded_002', 0)} 跌，p=0.00028，方向更稳。所以 BUSI 不能只看均值；退化病例是我们下一步要解释的对象。",
    f"我们把退化落到 token 分辨率。16×16 瓶颈里，面积 1% 的病灶约 1.5 个 token。按面积分组和 Spearman 相关看，TN3K 的 rho 只有 {tn3k_rho():.3f}，p=0.034，方向上“token 越少 ΔDice 越低”，但效应量很小；小病灶组均值并没有明显更差。所以 H3 只能算方向一致但证据不足，不能把退化简单归因于 token 稀释。",
    "代价方面：参数只多 5%，但 Transformer 的顺序/矩阵运算让训练和推理都变慢。所以是否使用 T-UNet 是条件决策：数据量足够、病灶中等以上、重视 HD95/边界时可以尝试；小数据、微小结节、低延迟场景不建议默认替换。",
    micro_note(),
    "最后三条结论：第一，T-UNet 的收益是条件的，TN3K 小涨、BUSI 均值受少数病例驱动；第二，增益不能只归因于参数，注意力有独立但有限的贡献，深度不是越深越好；第三，代价是参数 +5% 和额外延迟，是否使用要看数据量、病灶尺度、指标和延迟预算。局限是单 seed、无预训练、16×16 固定 token、BUSI 只有 66 张测试图。复现命令在页面上；分工是夏天宇主实验、潘冉消融统计、孟凡淇数据基线、郭煜微单元、王翰报告和 PPT。谢谢。",
]


def main(path):
    prs = Presentation(path)
    for slide, text in zip(prs.slides, NOTES):
        slide.notes_slide.notes_text_frame.text = text
    prs.save(path)
    print("notes added:", len(prs.slides))


if __name__ == "__main__":
    main(sys.argv[1])

# -*- coding: utf-8 -*-
"""Pages 01-04: cover, background, question, method."""
from common import (
    W, H, INK, NAVY, BLUE, STEEL, GREEN, MAUVE, ORANGE, PALE, PALE2,
    WHITE, GREY, LGREY, RED, SAGE, BG, BODY, NUM,
    T, N, R, L, C, PATH, bg, panel, card, header, takeaway, chip, badge,
    bullet, arrow_h, arrow_v, hairline, table, svg,
)
import data as D


def s01_cover():
    out = [bg()]
    # left text
    out.append(T(64, 128, "课程后续任务 · 单元 C（Transformer）", 13, BLUE, 700))
    out.append(T(64, 205, "只改一处：", 42, INK, 700))
    out.append(T(64, 258, "Transformer 瓶颈", 38, NAVY, 700))
    out.append(T(64, 306, "能否改善超声病灶分割？", 38, NAVY, 700))
    out.append(T(64, 352, "从前期 CNN 基线出发的一次控制变量实验", 17, GREY, 400))
    out.append(R(64, 380, 110, 4, MAUVE, 1, None, 0, 2))
    out.append(T(64, 420, "复用 BUSI/TN3K 与 4 组 CNN 基线  ·  新跑 6 组对照  ·  seed=42", 13, GREY))
    out.append(T(64, 560, "小组汇报 · 2026 年 11 月", 14, INK, 700))
    out.append(T(64, 590, "成员：夏天宇 · 潘冉 · 孟凡淇 · 郭煜 · 王翰", 12, GREY))

    # right token card
    out.append(card(790, 140, 395, 390, "white", 16))
    out.append(T(820, 182, "1/16 瓶颈：16 × 16 = 256 tokens", 14, NAVY, 700))
    # 6x6 token grid with heatmap-like colors
    colors = [
        ["#E9EDF0", "#E3E9EC", "#DDE5E8", "#E8EBEE", "#E1E7EA", "#EAEEF0"],
        ["#DDE5E8", "#C9D7DE", "#B9CDD6", "#C3D2D9", "#D5E0E5", "#E6EBEE"],
        ["#D6E1E6", "#B7CBD5", "#9DB8C6", "#AFC4CF", "#C8D7DE", "#E1E8EB"],
        ["#DCE5E9", "#B9CDD8", "#A5BFCC", "#B7CBD6", "#D0DDE3", "#E8EDEF"],
        ["#E2E9EC", "#CBD9E0", "#C0D1DA", "#CBD9E0", "#DFE7EB", "#ECF0F2"],
        ["#EBEFF1", "#E0E7EA", "#D9E2E7", "#E2E9EC", "#EBEFF1", "#F1F4F5"],
    ]
    x0, y0, cell, gap = 822, 205, 48, 7
    for r in range(6):
        for c in range(6):
            out.append(R(x0 + c * (cell + gap), y0 + r * (cell + gap), cell, cell,
                         colors[r][c], 1, None, 0, 4))
    # highlight lesion tokens
    out.append(R(x0 + 2 * (cell + gap), y0 + 2 * (cell + gap), cell, cell, MAUVE, 0.82, None, 0, 4))
    out.append(R(x0 + 3 * (cell + gap), y0 + 2 * (cell + gap), cell, cell, MAUVE, 0.55, None, 0, 4))
    out.append(R(x0 + 2 * (cell + gap), y0 + 3 * (cell + gap), cell, cell, ORANGE, 0.38, None, 0, 4))
    out.append(T(822, 505, "每个 token 覆盖 16×16 像素；小结节只占少数 token", 10.5, GREY))
    out.append(T(822, 525, "→ 这是 H3 “token 稀释”的结构基础", 10.5, MAUVE, 700))

    out.append(chip(790, 560, "x + Transformer(x)", w=210, h=30, fill="#F1EDF1", color="#7A5F78", size=12.5))
    out.append(T(1020, 580, "残差相加，起点接近 U-Net", 11, GREY))
    return svg("\n".join(out))


def s02_background():
    out = [bg()]
    out.append(header("01 / 任务定位", "我们复用了前期的数据和 CNN 基线", 2,
                      "课程要求：沿用公开数据集与 CNN 基线；本次选择单元 C（Transformer）"))
    out.append(T(1216, 121, "对应评价：与前期衔接 + 问题明确（20%）", 9, GREY, anchor="end"))
    # left card: table
    out.append(card(64, 215, 700, 360, "white", 14))
    out.append(T(88, 250, "我们复用的四组基线（测试集）", 14, NAVY, 700))
    rows = []
    for ds, u, a in [("BUSI", D.UNET_BUSI, D.ATT_BUSI), ("TN3K", D.UNET_TN3K, D.ATT_TN3K)]:
        for name, r in [("U-Net", u), ("Attention U-Net", a)]:
            rows.append([
                ds, name,
                D.f2(r["dice"]) if r else "—",
                D.fm(r["hd95"]) if r else "—",
                D.fm(r["params_m"]) if r else "—",
            ])
    out.append(table(88, 270, 652, [90, 220, 120, 120, 102],
                     ["数据集", "模型", "Dice", "HD95", "参数量(M)"], rows,
                     row_h=31, font_size=11.5, header_size=11))
    out.append(T(88, 500, "TN3K 的绝对指标更高（数据量约为 BUSI 的 4.5 倍），", 11.5, GREY))
    out.append(T(88, 522, "但两个数据集都存在明显的逐图方差。", 11.5, GREY))
    out.append(T(88, 552, "基线不是“弱”，而是已经靠近该数据/协议下的平台。", 11.5, MAUVE, 700))

    # right card: errors
    out.append(card(790, 215, 426, 360, "white", 14))
    out.append(T(814, 250, "我们从基线错误里找到切入点", 14, NAVY, 700))
    out.append(T(814, 274, "复用：BUSI/TN3K + U-Net/Attention U-Net", 9.5, GREY))
    errors = [
        ("1", "TN3K 漏检集中在小目标", "漏检图掩膜面积中位数 0.73%，全体为 7.03%。"),
        ("2", "BUSI 边界不规则", "HD95 均值 39–42 px，方差大；边界病例是主要失败来源。"),
        ("3", "Attention 只带来约 +1%", "逐图涨跌互现，说明局部门控不足以补全局上下文。"),
    ]
    yy = 304
    for num, title, desc in errors:
        out.append(badge(814, yy - 18, num, size=20, fill=MAUVE, r=11))
        out.append(T(846, yy - 4, title, 12.5, INK, 700))
        out.append(T(846, yy + 18, desc, 10.5, GREY))
        yy += 88
    out.append(takeaway("所以本次不改数据集、不重跑基线；只引入 Transformer Encoder，只改瓶颈这一处。", y=610, accent=MAUVE))
    return svg("\n".join(out))


def s03_question():
    out = [bg()]
    out.append(header("02 / 研究问题", "我们只回答一个可检验的问题", 3,
                      "少而深：先写假设，再用对照/消融验证"))
    out.append(card(64, 212, 1152, 86, "tint", 12))
    out.append(R(64, 212, 5, 86, MAUVE, 1, None, 0, 2))
    out.append(T(92, 245, "核心问题", 12, MAUVE, 700))
    out.append(T(92, 274, "相同数据、划分、seed 与训练预算下，把 Transformer Encoder 作为 U-Net 1/16 瓶颈的残差分支，是否值得？", 15.5, INK, 700))

    cards = [
        ("H1", "数据量条件", [
            "TN3K 训练集约为 BUSI 的 4.5 倍。",
            "若 Transformer 更吃数据，",
            "TN3K 的 ΔDice 应更大；",
            "BUSI 可能持平或退化。",
        ], STEEL),
        ("H2", "参数还是注意力", [
            "构造参数匹配的卷积瓶颈。",
            "若 T-UNet 不明显更高，",
            "增益只能解释为参数/深度，",
            "而不是全局交互。",
        ], GREEN),
        ("H3", "token 稀释", [
            "16×16 瓶颈中，1% 面积的",
            "病灶约 1.5 个 token。",
            "小病灶可能被全局注意力稀释，",
            "ΔDice 更低甚至退化。",
        ], MAUVE),
    ]
    x = 64
    for tag, title, lines, color in cards:
        out.append(card(x, 330, 360, 220, "white", 14))
        out.append(R(x, 330, 360, 5, color, 1, None, 0, 2))
        out.append(T(x + 24, 372, tag, 24, color, 700, family=NUM))
        out.append(T(x + 76, 370, title, 15, INK, 700))
        yy = 408
        for line in lines:
            out.append(T(x + 24, yy, line, 11.5, GREY))
            yy += 22
        x += 396

    out.append(takeaway("不是追求更大模型，而是回答：在什么条件下有效、为什么、代价是什么。", y=600, accent=MAUVE))
    return svg("\n".join(out))


def s04_method():
    out = [bg()]
    out.append(header("03 / 我们改了什么", "我们只改一处：1/16 瓶颈加 Transformer", 4,
                      "编码器 / 解码器 / 跳跃连接与 U-Net 完全一致；唯一变量是瓶颈"))

    # left: simplified U-Net diagram
    out.append(card(64, 212, 720, 390, "white", 14))
    ex, ew, eh = 100, 148, 48
    enc = [(260, "64 · 256²"), (325, "128 · 128²"), (390, "256 · 64²"), (455, "512 · 32²")]
    for y, label in enc:
        out.append(R(ex, y, ew, eh, STEEL, 0.92, None, 0, 7))
        out.append(T(ex + ew / 2, y + 29, label, 10.5, WHITE, 700, anchor="middle"))
    for (y1, _), (y2, _) in zip(enc[:-1], enc[1:]):
        out.append(arrow_v(ex + ew / 2, y1 + eh, y2 - y1 - eh + 2, BLUE, 1.2))
    # bottleneck
    bx, by, bw, bh = 330, 535, 220, 52
    out.append(R(bx, by, bw, bh, MAUVE, 0.95, None, 0, 8))
    out.append(T(bx + bw / 2, by + 22, "Transformer Encoder ×2", 11, WHITE, 700, anchor="middle"))
    out.append(T(bx + bw / 2, by + 41, "16×16 = 256 tokens", 10, WHITE, 400, anchor="middle"))
    # encoder bottom -> bottleneck left
    out.append(PATH("M174,503 L174,515 L330,515 L330,532", "none", BLUE, 1.2))
    out.append(PATH("M326,528 L330,536 L334,528", "none", BLUE, 1.2))
    # decoder
    dx = 620
    dec = [(455, "512 · 32²"), (390, "256 · 64²"), (325, "128 · 128²"), (260, "64 · 256²")]
    for y, label in dec:
        out.append(R(dx, y, ew, eh, GREEN, 0.92, None, 0, 7))
        out.append(T(dx + ew / 2, y + 29, label, 10.5, WHITE, 700, anchor="middle"))
    for (y1, _), (y2, _) in zip(dec[:-1], dec[1:]):
        # 解码器自下而上：箭头头部必须朝上
        tip = y2 + eh + 2
        out.append(L(dx + ew / 2, y1, dx + ew / 2, tip + 9, BLUE, 1.2))
        out.append(PATH(f"M{dx+ew/2-4},{tip+9} L{dx+ew/2},{tip} L{dx+ew/2+4},{tip+9}",
                        "none", BLUE, 1.2))
    # bottleneck right -> decoder bottom
    out.append(PATH("M550,561 L585,561 L585,479 L616,479", "none", BLUE, 1.2))
    out.append(PATH("M610,475 L618,479 L610,483", "none", BLUE, 1.2))
    out.append(T(320, 570, "1/16 瓶颈", 9.5, MAUVE, 700, anchor="end"))
    # skip connections（编码器 -> 解码器，箭头向右）
    for (y, _), (dy, _) in zip(enc, reversed(dec)):
        out.append(L(ex + ew, y + eh / 2, dx, dy + eh / 2, "#AEBCC9", 1.0, 0.9))
        out.append(PATH(f"M{dx-10},{dy+eh/2-4} L{dx-2},{dy+eh/2} L{dx-10},{dy+eh/2+4}",
                        "none", "#AEBCC9", 1.0))
    out.append(T(392, 235, "跳跃连接", 9.5, GREY, 400, anchor="middle"))
    out.append(T(100, 238, "输入 256×256×3", 9.5, GREY))
    out.append(T(620, 238, "输出 256×256×1", 9.5, GREY))

    # right: details
    out.append(card(804, 212, 412, 390, "white", 14))
    out.append(T(828, 250, "瓶颈内部", 14, NAVY, 700))
    items = [
        "1×1 投影到 d_model = 256",
        "展平为 16×16 = 256 个 token",
        "固定 2D 正弦位置编码",
        "2 层 Pre-LN；4 头；FFN 512；dropout 0.1",
        "投影回 1024 通道，残差相加",
        "新增参数 +1.58M（约 +5.1%）",
    ]
    yy = 286
    for item in items:
        out.append(R(828, yy - 7, 5, 5, MAUVE, 1, None, 0, 1))
        out.append(T(844, yy, item, 11.5, INK))
        yy += 32
    out.append(hairline(828, 1192, 500, LGREY))
    out.append(T(828, 528, "对照：参数匹配卷积瓶颈", 11.5, NAVY, 700))
    out.append(T(828, 552, "+1.59M；1×1→3×3→1×1 残差块；dropout 0.1", 10.5, GREY))
    out.append(T(828, 576, "目的：排除“只是参数变多”的解释", 10.5, MAUVE, 700))

    out.append(takeaway("唯一变量是瓶颈的全局交互；其他全部冻结。", y=620, accent=MAUVE))
    return svg("\n".join(out))

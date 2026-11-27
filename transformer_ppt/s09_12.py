# -*- coding: utf-8 -*-
"""Pages 09-12: token dilution, cost, micro-unit, conclusion."""
from common import (
    INK, NAVY, BLUE, STEEL, GREEN, MAUVE, ORANGE, PALE, PALE2,
    WHITE, GREY, LGREY, RED, SAGE, BG,
    T, N, R, L, C, PATH, bg, panel, card, header, takeaway, chip, badge,
    bullet, arrow_h, arrow_v, hairline, table, svg,
)
import data as D


def s09_token():
    out = [bg()]
    out.append(header("08 / 深入分析②（续）", "我们把退化落到 token 分辨率：小病灶被稀释了吗？", 9,
                      "按病灶面积分组；TN3K 相关性；证据强弱一起看"))
    # left: vector group bars + note (the raster scatter is in the report)
    out.append(card(64, 212, 700, 372, "white", 14))
    out.append(T(88, 248, "按病灶面积分组的平均 ΔDice", 14, NAVY, 700))
    groups = D.S_TN3K.get("groups", []) if D.S_TN3K else []
    # fallback groups
    if not groups:
        groups = [{"group": "小 (<1%)", "n": 0, "mean_delta": 0},
                  {"group": "中 (1-10%)", "n": 0, "mean_delta": 0},
                  {"group": "大 (≥10%)", "n": 0, "mean_delta": 0}]
    x0, y0, w, h = 130, 290, 560, 170
    base_y = y0 + h / 2
    out.append(L(x0, base_y, x0 + w, base_y, LGREY, 1.2))
    out.append(T(x0 - 8, base_y + 4, "0", 9, GREY, anchor="end"))
    max_abs = max(0.02, max(abs(g.get("mean_delta") or 0) for g in groups) * 1.3)
    bw = 110
    for i, g in enumerate(groups):
        v = g.get("mean_delta") or 0
        bh = abs(v) / max_abs * (h / 2)
        xx = x0 + 80 + i * 170
        color = MAUVE if v >= 0 else ORANGE
        if v >= 0:
            out.append(R(xx, base_y - bh, bw, bh, color, 0.9, None, 0, 3))
            out.append(T(xx + bw / 2, base_y - bh - 8, f"{v:+.4f}", 9.5, INK, 700, anchor="middle"))
        else:
            out.append(R(xx, base_y, bw, bh, color, 0.9, None, 0, 3))
            out.append(T(xx + bw / 2, base_y + bh + 16, f"{v:+.4f}", 9.5, INK, 700, anchor="middle"))
        out.append(T(xx + bw / 2, base_y + h / 2 + 20, g.get("group", "—"), 10, GREY, anchor="middle"))
        out.append(T(xx + bw / 2, base_y + h / 2 + 38, f"n={g.get('n', 0)}", 8.5, GREY, anchor="middle"))
    out.append(T(88, 530, "机制：1 个 token 覆盖 16×16 像素；面积 1% 的病灶约 1.5 个 token。", 10.5, GREY))
    out.append(T(88, 552, "若 token 稀释成立，小目标应更差；但分组结果只提供了弱证据。", 10.5, GREY))

    # right: stats + token grid
    out.append(card(790, 212, 426, 372, "white", 14))
    out.append(T(814, 248, "TN3K 相关性（ΔDice）", 14, NAVY, 700))
    rho = D.S_TN3K.get("spearman_token_rho", 0) if D.S_TN3K else 0
    p = D.S_TN3K.get("spearman_token_p", 1) if D.S_TN3K else 1
    out.append(T(814, 300, "token 占用", 11, GREY, 700))
    out.append(T(814, 338, f"ρ = {rho:.3f}", 25, MAUVE, 700, family="Arial"))
    out.append(T(1030, 338, f"p = {p:.3g}", 12, GREY, anchor="end"))
    out.append(hairline(814, 1192, 360, LGREY))
    out.append(T(814, 392, "面积占比", 11, GREY, 700))
    rho2 = D.S_TN3K.get("spearman_area_rho", 0) if D.S_TN3K else 0
    p2 = D.S_TN3K.get("spearman_area_p", 1) if D.S_TN3K else 1
    out.append(T(814, 430, f"ρ = {rho2:.3f}", 20, STEEL, 700, family="Arial"))
    out.append(T(1030, 430, f"p = {p2:.3g}", 12, GREY, anchor="end"))
    out.append(T(814, 480, "H3 判定", 11, GREY, 700))
    out.append(T(814, 508, D.h3, 20, MAUVE if D.h3 == "支持" else ORANGE, 700))
    out.append(T(814, 540, "结论依赖方向与效应量，不只看 p 值。", 9.5, GREY))
    out.append(takeaway(f"H3：{D.h3}。token 稀释只有弱证据，不能把退化简单归因于结构。", y=610, accent=MAUVE))
    return svg("\n".join(out))


def s10_cost():
    out = [bg()]
    out.append(header("09 / 代价", "我们算了一笔账：参数、训练、推理与适用边界", 10,
                      "什么条件下值得用，什么条件下不建议"))
    out.append(card(64, 212, 560, 372, "white", 14))
    out.append(T(88, 248, "成本（RTX 3070）", 14, NAVY, 700))
    rows = []
    for tag, label in [
        ("unet_busi", "U-Net / BUSI"), ("tunet_busi", "T-UNet / BUSI"),
        ("unet_tn3k", "U-Net / TN3K"), ("tunet_tn3k", "T-UNet / TN3K"),
        ("convcap_tn3k", "卷积对照 / TN3K"),
    ]:
        c = D.COST.get(tag) if D.COST else None
        rows.append([
            label,
            D.fm(c.get("params_m")) if c else "—",
            D.f1(c.get("train_min")) if c and c.get("train_min") is not None else "—",
            D.fm(c.get("inference_ms_per_image")) if c else "—",
        ])
    out.append(table(88, 282, 512, [210, 110, 100, 100],
                     ["模型 / 数据集", "参数量(M)", "训练(min)", "推理(ms)"], rows,
                     row_h=30, font_size=10.5, header_size=9.5,
                     highlight_rows={1, 3}))
    out.append(T(88, 530, "Transformer 分支约 +5% 参数；顺序/矩阵运算带来额外延迟。", 10.5, GREY))

    # right: 2x2 decision matrix
    out.append(card(650, 212, 566, 372, "white", 14))
    out.append(T(674, 248, "适用条件（探索性建议）", 14, NAVY, 700))
    mx, my, mw, mh = 720, 290, 430, 230
    out.append(R(mx, my, mw, mh, "#FAFBFB", 1, LGREY, 0.8))
    out.append(L(mx + mw / 2, my, mx + mw / 2, my + mh, LGREY, 1))
    out.append(L(mx, my + mh / 2, mx + mw, my + mh / 2, LGREY, 1))
    out.append(T(mx + mw / 2, my + mh + 22, "数据量 →", 10, GREY, anchor="middle"))
    out.append(T(mx - 14, my + mh / 2, "病灶尺度 →", 10, GREY, anchor="middle"))
    # quadrant labels
    quads = [
        (mx + 18, my + 30, "小数据 · 大病灶", "谨慎：先做参数匹配对照", "#F3F0E9"),
        (mx + mw / 2 + 18, my + 30, "大数据 · 大病灶", "可尝试 T-UNet", "#EEF2F4"),
        (mx + 18, my + mh / 2 + 30, "小数据 · 小结节", "不建议默认替换（BUSI）", "#F6E9E7"),
        (mx + mw / 2 + 18, my + mh / 2 + 30, "大数据 · 小结节", "需更高分辨率 token", "#F1EDF1"),
    ]
    for qx, qy, title, desc, fill in quads:
        out.append(R(qx - 4, qy - 20, 190, 78, fill, 0.9, None, 0, 6))
        out.append(T(qx + 4, qy, title, 10.5, INK, 700))
        out.append(T(qx + 4, qy + 22, desc, 8.8, GREY))
    out.append(T(674, 556, "证据来自本实验；跨数据集使用需重新验证。", 9, GREY))
    out.append(takeaway("所以是否使用 T-UNet 是条件决策：看“增益/延迟比”，而不是单看 Dice。", y=610, accent=ORANGE))
    return svg("\n".join(out))


def s11_micro():
    out = [bg()]
    done = D.MICRO is not None
    out.append(header("10 / 微单元", "数据侧对照：生成数据能否超过“多看几遍真实数据”？", 11,
                      "单元 B 微单元；mask-conditioned VAE + 5 组对照 × 3 seeds；负结果也如实报告" if done
                      else "mask-conditioned VAE 小规模实验"))
    out.append(T(1216, 121, "对应：微单元 / 跨模型比较", 9, GREY, anchor="end"))
    # pipeline
    out.append(card(64, 212, 700, 372, "white", 14))
    out.append(T(88, 248, "已完成：生成 → 对照 → 泄漏审计" if done
                 else "mask-conditioned VAE 的对照设计", 13.5, NAVY, 700))
    boxes = [
        (96, 300, 150, 62, "BUSI 训练集\n517 对", STEEL),
        (300, 300, 150, 62, "mask-conditioned\nVAE", MAUVE),
        (504, 300, 150, 62, "合成 517 /\n1034 对", GREEN),
        (504, 440, 150, 62, "U-Net\n下游", BLUE),
    ]
    for x, y, w, h, label, color in boxes:
        out.append(R(x, y, w, h, color, 0.92, None, 0, 8))
        lines = label.split("\n")
        for i, line in enumerate(lines):
            out.append(T(x + w / 2, y + 26 + i * 18, line, 9.8, WHITE, 700, anchor="middle"))
    out.append(arrow_h(246, 331, 50, BLUE, 1.4))
    out.append(arrow_h(450, 331, 50, BLUE, 1.4))
    out.append(L(579, 362, 579, 440, BLUE, 1.4))
    out.append(PATH("M575,433 L579,441 L583,433", "none", BLUE, 1.4))
    out.append(T(596, 410, "增强训练", 9.5, GREY))
    # controls
    out.append(T(96, 416, "5 组对照 × 3 seeds", 11, NAVY, 700))
    controls = [
        "① 真实数据（基线）",
        "② 真实×2 重复采样（关键控制）",
        "③ 真实 + 合成 517",
        "④ 真实 + 合成 1034",
        "⑤ 仅合成 517",
    ]
    yy = 440
    for c in controls:
        out.append(R(96, yy - 6, 4, 4, MAUVE, 1, None, 0, 1))
        out.append(T(110, yy, c, 9.4, GREY))
        yy += 21
    if done:
        rep_gain = D.micro_mean("real_repeat2") - D.micro_mean("real")
        out.append(T(96, 556, f"真实×2 比真实 {rep_gain:+.4f}；先问是否超过它，再谈生成数据。",
                     9.2, ORANGE, 700))
    else:
        out.append(T(96, 556, "先问是否超过②，再谈生成数据是否有效。", 9.5, ORANGE, 700))

    # right: results
    out.append(card(790, 212, 426, 372, "white", 14))
    out.append(T(814, 248, "真实测试集 Dice（3 seeds）", 13, NAVY, 700))
    if done:
        rows = [
            ["真实", D.f2(D.micro_mean("real")), "—"],
            ["真实×2", D.f2(D.micro_mean("real_repeat2")), "—"],
            ["+合成 517", D.f2(D.micro_mean("real_synth517")), D.fp(D.micro_delta_repeat("real_synth517"))],
            ["+合成 1034", D.f2(D.micro_mean("real_synth1034")), D.fp(D.micro_delta_repeat("real_synth1034"))],
            ["仅合成", D.f2(D.micro_mean("synth517")), D.fp(D.micro_delta_repeat("synth517"))],
        ]
        out.append(table(808, 280, 392, [140, 108, 144],
                         ["条件", "Dice", "Δ vs 真实×2"], rows,
                         row_h=30, font_size=9.6, header_size=9.6, highlight_rows=[3]))
        dd = D.micro_delta_repeat("real_synth1034")
        p = D.micro_p_repeat("real_synth1034")
        out.append(T(814, 476, f"Δ(+1034 − 真实×2) = {dd:+.4f}", 10.5, MAUVE, 700))
        out.append(T(814, 502, f"Wilcoxon p = {p:.4f}；仅合成 = {D.f2(D.micro_mean('synth517'))}",
                     9.2, GREY))
        try:
            leak = (f"泄漏审计：到测试集最近邻 SSIM 最大 "
                    f"{D.MICRO_AUD['synthetic']['nn_test_ssim_max']:.3f}，未发现复制。")
        except Exception:
            leak = "泄漏审计：合成图对测试集做最近邻检查。"
        out.append(T(814, 528, leak, 8.8, GREY))
        out.append(T(814, 552, "结论：先看是否超过重复采样控制。", 9.5, ORANGE, 700))
    else:
        out.append(T(814, 286, "结果尚未生成", 11, MAUVE, 700))
        out.append(T(814, 312, "运行 bash run_micro_experiment.sh", 9.5, GREY))
        out.append(T(814, 340, "判定规则：真实+生成 > 真实×2，", 9.3, GREY))
        out.append(T(814, 362, "且 3 个种子方向一致。", 9.3, GREY))
        out.append(T(814, 400, "泄漏审计：合成图对测试集做最近邻。", 9.3, GREY))
    out.append(takeaway("所以数据侧也没有免费午餐：先控制重复采样，再谈生成增益。", y=610, accent=MAUVE))
    return svg("\n".join(out))


def s12_conclusion():
    out = [bg()]
    out.append(header("11 / 结论与分工", "我们带走的结论、复现方式与分工", 12,
                      "是否有效 · 为什么 · 代价 · 怎么复现"))
    out.append(T(1216, 121, "对应评价：表达 + 协作（20%）", 9, GREY, anchor="end"))
    cards = [
        ("1", "是否有效", f"BUSI ΔDice={D.delta_busi:+.4f}" if D.delta_busi is not None else "BUSI ΔDice=—",
         f"TN3K ΔDice={D.delta_tn3k:+.4f}" if D.delta_tn3k is not None else "TN3K ΔDice=—",
         f"H1：{D.h1}", MAUVE),
        ("2", "为什么", f"T-UNet − 卷积对照 = {D.cap_diff:+.4f}" if D.cap_diff is not None else "T-UNet − 卷积对照 = —",
         f"token 稀释：H3 {D.h3}", "增益须同时看注意力机制与参数容量", STEEL),
        ("3", "代价", f"参数仅 +5%", "但训练/推理均增加",
         "小数据 + 微小结节：不建议默认替换", ORANGE),
    ]
    x = 64
    for num, title, line1, line2, line3, color in cards:
        out.append(card(x, 215, 360, 250, "white", 14))
        out.append(R(x, 215, 360, 5, color, 1, None, 0, 2))
        out.append(T(x + 24, 260, num, 26, color, 700, family="Arial"))
        out.append(T(x + 58, 258, title, 16, INK, 700))
        out.append(T(x + 24, 305, line1, 13, NAVY, 700))
        out.append(T(x + 24, 332, line2, 11, GREY))
        out.append(T(x + 24, 370, line3, 10.5, color, 700))
        x += 396

    # limitations + closing
    out.append(card(64, 495, 720, 100, "tint", 12))
    out.append(T(88, 525, "局限", 12, NAVY, 700))
    out.append(T(88, 550, "单 seed · 无预训练 · 16×16 固定 token · BUSI 仅 66 张测试 · 无患者级元数据", 10.5, GREY))
    out.append(T(88, 574, "结论应视为探索性证据；多种子与更高分辨率 token 是下一步。", 10.5, GREY))
    out.append(card(804, 495, 412, 100, "white", 12))
    out.append(T(828, 525, "提交与复现", 12, NAVY, 700))
    out.append(T(828, 552, "bash run_transformer.sh", 11.5, MAUVE, 700, family="Arial"))
    out.append(T(828, 574, "bash run_micro_experiment.sh", 11.5, MAUVE, 700, family="Arial"))
    out.append(T(828, 590, "代码 / 说明文档 / 报告：仓库 + docs/", 8.5, GREY))
    out.append(T(64, 620, "分工：夏天宇（主实验）｜潘冉（消融统计）｜孟凡淇（数据基线）｜郭煜（微单元）｜王翰（报告/PPT）",
                 10.5, GREY))
    out.append(T(64, 655, "谢谢 · Q&A", 22, NAVY, 700))
    return svg("\n".join(out))

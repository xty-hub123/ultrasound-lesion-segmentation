"""生成 Transformer 瓶颈单元实验报告（DOCX，可转 PDF）。

用法:
    python src/make_report_transformer.py
    soffice --headless --convert-to pdf --outdir docs docs/Transformer瓶颈单元实验报告.docx

依赖:
    outputs/metrics/transformer_comparison.json
    outputs/metrics/transformer_analysis.json
    outputs/figures/transformer_*.png
"""
from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
METRIC_DIR = ROOT / "outputs" / "metrics"
FIG_DIR = ROOT / "outputs" / "figures"
DOC_DIR = ROOT / "docs"
DOC_PATH = DOC_DIR / "Transformer瓶颈单元实验报告.docx"

COLOR_MAIN = RGBColor(0x3E, 0x5A, 0x66)
COLOR_SUB = RGBColor(0x4A, 0x65, 0x72)
COLOR_GRAY = RGBColor(0x66, 0x66, 0x66)
SHADE_HEAD = "DCE4E8"
SHADE_BOX = "E8EEF1"
SHADE_SOFT = "F3F5F6"


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(value, digits=4):
    return "—" if value is None else f"{value:.{digits}f}"


def pct(value, digits=1):
    return "—" if value is None else f"{value * 100:.{digits}f}%"


def set_run_font(run, east="宋体", size=10.5, bold=False,
                 color: RGBColor | None = None, ascii_font="Times New Roman"):
    run.font.name = ascii_font
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), east)
    run.font.size = Pt(size)
    run.bold = bold
    if color is not None:
        run.font.color.rgb = color


def add_para(doc, text, indent=True, size=10.5, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
             space_after=4, line_spacing=1.4, bold=False, color=None):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = line_spacing
    if indent:
        p.paragraph_format.first_line_indent = Cm(0.74)
    run = p.add_run(text)
    set_run_font(run, "宋体", size, bold, color)
    return p


def add_lead_para(doc, lead, text, size=10.5):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.4
    p.paragraph_format.first_line_indent = Cm(0.74)
    run_lead = p.add_run(lead)
    set_run_font(run_lead, "宋体", size, True, COLOR_MAIN)
    run_text = p.add_run(text)
    set_run_font(run_text, "宋体", size)
    return p


def add_heading(doc, text, level):
    p = doc.add_heading(text, level=level)
    sizes = {1: 16, 2: 13.5, 3: 11.5}
    color = COLOR_MAIN if level == 1 else (COLOR_SUB if level == 2 else RGBColor(0x33, 0x33, 0x33))
    for run in p.runs:
        set_run_font(run, "微软雅黑", sizes[level], True, color)
    p.paragraph_format.space_before = Pt(14 if level == 1 else 10)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    return p


def add_caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(8)
    run = p.add_run(text)
    set_run_font(run, "宋体", 9, False, COLOR_GRAY)


def add_figure(doc, filename, width_cm, caption):
    path = Path(filename)
    if not path.is_absolute():
        path = FIG_DIR / filename
    if not path.exists():
        add_para(doc, f"[缺少图文件：{filename}]", indent=False, align=WD_ALIGN_PARAGRAPH.CENTER)
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    add_caption(doc, caption)


def shade_cell(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def add_table(doc, headers, rows, widths=None, font_size=8.5, caption=None):
    if caption:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(caption)
        set_run_font(run, "宋体", 9, True, COLOR_GRAY)
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    for i, header in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        run = p.add_run(header)
        set_run_font(run, "微软雅黑", font_size, True)
        shade_cell(cell, SHADE_HEAD)
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i > 0 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            run = p.add_run(str(value))
            set_run_font(run, "宋体", font_size)
    if widths:
        for row in table.rows:
            for i, width in enumerate(widths):
                row.cells[i].width = Cm(width)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_page_number(section):
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    set_run_font(run, "宋体", 9, False, COLOR_GRAY)
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_end)


def setup_document():
    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.2)
    section.bottom_margin = Cm(2.0)
    section.left_margin = Cm(2.4)
    section.right_margin = Cm(2.4)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.font.size = Pt(10.5)

    header = section.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = header.add_run("《深度学习与医学应用》课程后续任务 ｜ Transformer 瓶颈单元")
    set_run_font(run, "宋体", 8, False, COLOR_GRAY)

    add_page_number(section)
    return doc


def cover(doc, data):
    for _ in range(2):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r = p.add_run("《深度学习与医学应用》课程后续任务 · 单元 C（Transformer）")
    set_run_font(r, "微软雅黑", 11, False, COLOR_GRAY)

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run("Transformer 瓶颈能否改善超声病灶分割？")
    set_run_font(r, "微软雅黑", 24, True, COLOR_MAIN)

    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(18)
    r = p.add_run("U-Net + Transformer Encoder 的控制变量实验")
    set_run_font(r, "微软雅黑", 14, False, COLOR_SUB)

    info = [
        ("实验单元", "单元 C：Transformer（主单元）+ 单元 B：生成式增强（微单元）"),
        ("数据集", "BUSI 乳腺超声 + TN3K 甲状腺超声"),
        ("基线", "U-Net / Attention U-Net（前期四组实验结果直接复用）"),
        ("小组 / 成员", "夏天宇、潘冉、孟凡淇、郭煜、王翰"),
        ("日期", "2026 年 11 月"),
    ]
    table = doc.add_table(rows=len(info), cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    table.autofit = False
    for i, (k, v) in enumerate(info):
        cells = table.rows[i].cells
        cells[0].width = Cm(3.0)
        cells[1].width = Cm(12.0)
        cells[0].text = ""
        p = cells[0].paragraphs[0]
        r = p.add_run(k)
        set_run_font(r, "宋体", 10, True, COLOR_GRAY)
        cells[1].text = ""
        p = cells[1].paragraphs[0]
        r = p.add_run(v)
        set_run_font(r, "宋体", 10)

    doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run("核心结果一览（测试集）")
    set_run_font(r, "微软雅黑", 11, True, COLOR_MAIN)

    box = doc.add_table(rows=3, cols=3)
    box.style = "Table Grid"
    box.alignment = WD_TABLE_ALIGNMENT.CENTER
    headers = ["指标", "BUSI", "TN3K"]
    for i, h in enumerate(headers):
        cell = box.rows[0].cells[i]
        cell.text = ""
        shade_cell(cell, SHADE_HEAD)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(h)
        set_run_font(r, "微软雅黑", 9, True, COLOR_MAIN)
    rows = [
        ("T-UNet Dice", data["dice_busi"], data["dice_tn3k"]),
        ("ΔDice vs U-Net", f"{data['delta_busi']:+.4f}", f"{data['delta_tn3k']:+.4f}"),
    ]
    for ridx, (label, v1, v2) in enumerate(rows, start=1):
        cells = box.rows[ridx].cells
        for cidx, (value, fill) in enumerate([(label, "F7F7F7"), (v1, SHADE_BOX), (v2, SHADE_BOX)]):
            cells[cidx].text = ""
            shade_cell(cells[cidx], fill)
            p = cells[cidx].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(str(value))
            set_run_font(r, "微软雅黑" if cidx else "宋体", 10, True, COLOR_MAIN if cidx else RGBColor(0x44, 0x44, 0x44))

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    r = p.add_run(data["one_line"])
    set_run_font(r, "宋体", 9.5, True, COLOR_SUB)

    doc.add_page_break()


def collect():
    comp = load_json(METRIC_DIR / "transformer_comparison.json")
    ana = load_json(METRIC_DIR / "transformer_analysis.json")

    def get(ds, name):
        for r in comp:
            if r["dataset"] == ds and r["name"] == name:
                return r
        return None

    unet_busi = get("BUSI", "U-Net")
    att_busi = get("BUSI", "Attention U-Net")
    tunet_busi = get("BUSI", "T-UNet")
    unet_tn3k = get("TN3K", "U-Net")
    att_tn3k = get("TN3K", "Attention U-Net")
    tunet_tn3k = get("TN3K", "T-UNet")
    cap_tn3k = get("TN3K", "卷积容量对照")
    one_l = get("TN3K", "T-UNet 1 层")
    four_l = get("TN3K", "T-UNet 4 层")
    no_pos = get("TN3K", "T-UNet 无位置编码")

    if any(x is None for x in [unet_busi, tunet_busi, unet_tn3k, tunet_tn3k]):
        raise SystemExit("缺少主实验结果：请先运行 run_transformer.sh 并确认 transformer_comparison.json 完整。")

    delta_busi = tunet_busi["dice"] - unet_busi["dice"]
    delta_tn3k = tunet_tn3k["dice"] - unet_tn3k["dice"]
    delta_att_busi = tunet_busi["dice"] - att_busi["dice"] if att_busi else None
    delta_att_tn3k = tunet_tn3k["dice"] - att_tn3k["dice"] if att_tn3k else None

    s_busi = ana["summaries"]["busi"]
    s_tn3k = ana["summaries"]["tn3k"]

    h1 = "支持" if (delta_tn3k > delta_busi and delta_tn3k > 0) else (
        "部分支持" if delta_tn3k > 0 else "未获支持"
    )
    if cap_tn3k is not None:
        cap_diff = tunet_tn3k["dice"] - cap_tn3k["dice"]
        h2 = "支持" if cap_diff > 0.002 else ("证据不足" if cap_diff > -0.002 else "未获支持")
    else:
        cap_diff = None
        h2 = "未完成"
    rho = s_tn3k["spearman_token_rho"]
    p_tok = s_tn3k["spearman_token_p"]
    h3 = "支持" if (rho > 0.1 and p_tok < 0.05) else ("方向一致但证据不足" if rho > 0 else "未获支持")

    data = {
        "unet_busi": unet_busi, "att_busi": att_busi, "tunet_busi": tunet_busi,
        "unet_tn3k": unet_tn3k, "att_tn3k": att_tn3k, "tunet_tn3k": tunet_tn3k,
        "cap_tn3k": cap_tn3k, "one_l": one_l, "four_l": four_l, "no_pos": no_pos,
        "delta_busi": delta_busi, "delta_tn3k": delta_tn3k,
        "delta_att_busi": delta_att_busi, "delta_att_tn3k": delta_att_tn3k,
        "cap_diff": cap_diff, "h1": h1, "h2": h2, "h3": h3,
        "s_busi": s_busi, "s_tn3k": s_tn3k,
        "dice_busi": fmt(tunet_busi["dice"]),
        "dice_tn3k": fmt(tunet_tn3k["dice"]),
        "one_line": "",
        "ana": ana,
    }
    data["one_line"] = (
        f"T-UNet 相对 U-Net：BUSI ΔDice={delta_busi:+.4f}，TN3K ΔDice={delta_tn3k:+.4f}；"
        f"参数 +{tunet_busi['params_m'] - unet_busi['params_m']:.2f}M。"
    )
    return data


def write_abstract(doc, d):
    add_heading(doc, "摘要", 1)
    text = (
        f"本实验复用 BUSI 与 TN3K 两个超声数据集及前期 U-Net/Attention U-Net 基线，"
        f"只把 U-Net 的 1/16 瓶颈替换为 Transformer Encoder 残差分支，其余编码器、解码器、"
        f"跳跃连接与训练协议完全不变。测试集上，T-UNet 的 Dice 为 BUSI {fmt(d['tunet_busi']['dice'])}、"
        f"TN3K {fmt(d['tunet_tn3k']['dice'])}，相对 U-Net 分别变化 {d['delta_busi']:+.4f} 与 "
        f"{d['delta_tn3k']:+.4f}。"
        f"消融显示，参数匹配的卷积瓶颈对照为 TN3K Dice {fmt(d['cap_tn3k']['dice']) if d['cap_tn3k'] else '—'}，"
        f"与 T-UNet 的差为 {d['cap_diff']:+.4f}（H2：{d['h2']}）。"
        f"逐图分析中，BUSI 平均 ΔDice={d['s_busi']['mean_delta_dice']:+.4f}、"
        f"中位 {d['s_busi']['median_delta_dice']:+.4f}、Wilcoxon p={d['s_busi']['wilcoxon_dice_p']:.3g}；"
        f"TN3K 平均 ΔDice={d['s_tn3k']['mean_delta_dice']:+.4f}、"
        f"中位 {d['s_tn3k']['median_delta_dice']:+.4f}、p={d['s_tn3k']['wilcoxon_dice_p']:.3g}。"
        f"TN3K 的 ΔDice 与 16×16 token 占用的 Spearman ρ={d['s_tn3k']['spearman_token_rho']:.3f}"
        f"（p={d['s_tn3k']['spearman_token_p']:.3g}，H3：{d['h3']}）。"
        f"结论是：Transformer 瓶颈的平均收益可以存在，但逐图分布、机制归因与参数/推理成本必须一起报告。"
    )
    add_para(doc, text)
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(2)
    r = p.add_run("关键词：超声分割；Transformer Encoder；U-Net；控制变量；小目标")
    set_run_font(r, "宋体", 9.5, True, COLOR_GRAY)


def write_background(doc, d):
    add_heading(doc, "1 问题与背景", 1)
    add_heading(doc, "1.1 前期 CNN 基线与典型错误", 2)
    add_para(
        doc,
        f"前期在同一划分、同一训练协议下完成了 U-Net 与 Attention U-Net 的四组实验："
        f"BUSI 测试集 Dice 分别为 {fmt(d['unet_busi']['dice'])} / {fmt(d['att_busi']['dice'])}，"
        f"TN3K 为 {fmt(d['unet_tn3k']['dice'])} / {fmt(d['att_tn3k']['dice'])}。"
        f"Attention U-Net 只带来约 1% 的相对提升，且逐图涨跌互现；TN3K 的漏检集中在小目标"
        f"（漏检图掩膜面积中位数 0.73%，全体为 7.03%），BUSI 的 HD95 方差较大、边界不规则病例仍是主要失败来源。"
    )
    add_para(
        doc,
        "这些现象提示：卷积的感受野是局部的，跳跃连接虽然传递了浅层细节，但瓶颈层缺少全局上下文；"
        "Attention U-Net 的注意力门控仍是在局部卷积特征上做逐像素加权，不能替代全局 token 之间的信息交换。"
    )
    add_heading(doc, "1.2 为什么选择 Transformer", 2)
    add_para(
        doc,
        "Transformer Encoder 通过自注意力在任意两个 token 之间直接建立联系，理论上更适合建模"
        "病灶与周围组织、双侧腺体、甲状腺叶等长程关系。但它缺少卷积的局部性与平移等变性，"
        "通常更依赖数据量和预训练。因此本实验不追求“更大模型”，而是控制所有其他变量，只回答一个条件性问题："
        "在相同数据与训练预算下，全局自注意力瓶颈是否值得？"
    )
    add_heading(doc, "1.3 核心问题与假设", 2)
    add_para(doc, "核心问题：把 Transformer Encoder 作为 U-Net 1/16 瓶颈的残差分支，能否稳定提升超声病灶分割？收益来自注意力本身还是参数增加？在什么数据量/病灶尺度下有效？代价多大？")
    add_para(doc, "H1：数据量更大的 TN3K 上收益应比 BUSI 更明显；BUSI 可能持平或退化。", indent=False)
    add_para(doc, "H2：收益不能只由参数增加解释；参数匹配的卷积瓶颈对照应弱于 T-UNet。", indent=False)
    add_para(doc, "H3：1/16 瓶颈把图像压缩为 16×16=256 个 token，小结节只占少数 token，存在“token 稀释”；小病灶的 ΔDice 应更低，甚至退化。", indent=False)


def write_method(doc, d):
    add_heading(doc, "2 方法", 1)
    add_heading(doc, "2.1 总体设计：只改一处", 2)
    add_para(
        doc,
        "T-UNet 的编码器、解码器、跳跃连接、输出层与 U-Net 完全相同，唯一改动是在 1/16 瓶颈"
        "（1024 通道、16×16 空间）增加 Transformer Encoder 残差分支。这样任何差异都可归因于"
        "“瓶颈是否使用全局自注意力”，而不是骨干网络、训练策略或参数量级的变化。"
    )
    add_figure(doc, "transformer_architecture.png", 15.5, "图 1  T-UNet 结构示意：编码器/解码器与 U-Net 一致，仅在 1/16 瓶颈增加 Transformer 残差分支")
    add_heading(doc, "2.2 Transformer 瓶颈", 2)
    add_para(
        doc,
        "设瓶颈特征为 F∈R^{1024×16×16}。先用 1×1 卷积投影到 d_model=256，展平为 256 个 token；"
        "加入固定 2D 正弦位置编码后，送入 2 层 Pre-LN Transformer Encoder（4 头自注意力，FFN 512，dropout 0.1）；"
        "输出再投影回 1024 通道，与 F 残差相加。残差输出投影采用小方差初始化（std=0.02），"
        "训练端到端进行，不使用门控。"
    )
    add_para(
        doc,
        "每个 Encoder 块为：z←z+MHSA(LN(z))，z←z+FFN(LN(z))。自注意力在 256 个 token 上计算，"
        "计算量远小于在 256×256 像素上做全局注意力的方案，适合 8GB 显存。"
    )
    add_heading(doc, "2.3 参数匹配的卷积对照", 2)
    add_para(
        doc,
        "为排除“只是参数变多”的解释，构造 ConvCapacityBottleneck：用 2 个 1×1→3×3→1×1 的残差卷积块，"
        "中间通道 204，使新增参数量为 1.59M，与 Transformer 分支的 1.58M 相差小于 1%；"
        "dropout 率与 Transformer 分支一致，均为 0.1。该对照保留局部卷积归纳偏置，"
        "但不做 token 间的全局交互。"
    )
    add_heading(doc, "2.4 公平性与可复现性", 2)
    add_para(
        doc,
        "所有新模型从头训练，不使用任何预训练权重，避免“结构 vs 预训练”混淆；数据划分、增强、"
        "损失、优化器、学习率、早停、batch size、随机种子与前期基线完全一致。"
        "每组实验保存完整 args 与 checkpoint，评估脚本按 args 重建模型，保证可复现。"
    )


def write_settings(doc, d):
    add_heading(doc, "3 实验设置", 1)
    add_heading(doc, "3.1 数据与划分", 2)
    add_table(
        doc,
        ["数据集", "训练", "验证", "测试", "划分来源"],
        [
            ["BUSI", "517", "64", "66", "benign/malignant 分层 8:1:1，seed=42"],
            ["TN3K", "2303", "576", "614", "官方 MainPatient 划分"],
        ],
        widths=[2.2, 2.0, 2.0, 2.0, 8.0],
        caption="表 1  数据与划分（与前期 CNN 基线完全一致）",
    )
    add_para(
        doc,
        "BUSI 剔除 normal 类（无病灶，无法做二值分割评估），掩膜为 1-bit PNG，多掩膜取逐像素最大值；"
        "TN3K 掩膜值 0–255（重采样抗锯齿），统一按 >127 二值化。输入统一为 256×256，ImageNet 归一化。"
    )
    add_heading(doc, "3.2 训练协议", 2)
    add_para(
        doc,
        "损失为 BCEWithLogits + Soft Dice；Adam(lr=1e-3) + 余弦退火至 1e-5；150 epochs，早停 patience=30，"
        "监控验证集 Dice；batch 16；混合精度；训练集增强为水平翻转、旋转 ±25°、缩放平移、亮度对比度。"
        "所有实验使用 seed=42。"
    )
    add_heading(doc, "3.3 指标与统计", 2)
    add_para(
        doc,
        "主指标为 Dice、IoU、HD95，辅以 SE/SP/ACC；同时报告参数量、训练总时长与单图推理时间。"
        "逐图配对比较使用 Wilcoxon 符号秩检验；按病灶面积占比分为小（<1%）、中（1–10%）、大（≥10%）三组；"
        "计算 ΔDice 与面积占比、16×16 token 占用的 Spearman 相关。所有 p 值仅作探索性证据，不做多重比较校正。"
    )
    add_heading(doc, "3.4 计算环境", 2)
    add_para(
        doc,
        "Python 3.10（conda env deepcre_tpm），PyTorch 2.5.1+cu121；GPU 为 NVIDIA RTX 3070 8GB；"
        "推理时间在 batch=1、预热 10 次后取 50 次平均。训练时间来自各自日志的逐 epoch 秒数之和。"
    )


def main_table_rows(d):
    rows = []
    for ds, unet, att, tunet in [
        ("BUSI", d["unet_busi"], d["att_busi"], d["tunet_busi"]),
        ("TN3K", d["unet_tn3k"], d["att_tn3k"], d["tunet_tn3k"]),
    ]:
        for name, r in [("U-Net", unet), ("Attention U-Net", att), ("T-UNet", tunet)]:
            delta = r["dice"] - unet["dice"]
            rows.append([
                ds, name, fmt(r["dice"]), fmt(r["iou"]), fmt(r["hd95"], 2),
                fmt(r["params_m"], 2), "—" if name == "U-Net" else f"{delta:+.4f}",
            ])
    return rows


def ablation_rows(d):
    rows = []
    for name in ["U-Net", "T-UNet", "T-UNet 1 层", "T-UNet 4 层", "T-UNet 无位置编码", "卷积容量对照"]:
        r = next((x for x in [d["unet_tn3k"], d["tunet_tn3k"], d["one_l"], d["four_l"], d["no_pos"], d["cap_tn3k"]] if x and x["name"] == name), None)
        if r is None:
            continue
        rows.append([
            name, fmt(r["dice"]), fmt(r["iou"]), fmt(r["hd95"], 2),
            fmt(r["params_m"], 2), "—" if r["train_min"] is None else fmt(r["train_min"], 1),
        ])
    return rows


def paired_rows(d):
    rows = []
    for ds, label in [("busi", "BUSI"), ("tn3k", "TN3K")]:
        s = d["ana"]["summaries"][ds]
        rows.append([
            label, str(s["n"]),
            f"{s['mean_delta_dice']:+.4f}", f"{s['median_delta_dice']:+.4f}",
            f"{s['wilcoxon_dice_p']:.3g}" if s["wilcoxon_dice_p"] is not None else "—",
            f"{s['improved_002']}/{s['degraded_002']}/{s['stable_002']}",
        ])
    return rows


def group_rows(d):
    rows = []
    for ds, label in [("busi", "BUSI"), ("tn3k", "TN3K")]:
        for g in d["ana"]["summaries"][ds]["groups"]:
            rows.append([
                label, g["group"], str(g["n"]),
                "—" if g["mean_delta"] is None else f"{g['mean_delta']:+.4f}",
                f"{g['improved']}/{g['degraded']}",
            ])
    return rows


def cost_rows(d):
    rows = []
    cost = d["ana"]["cost"]
    for tag, label in [
        ("unet_busi", "U-Net / BUSI"), ("tunet_busi", "T-UNet / BUSI"),
        ("unet_tn3k", "U-Net / TN3K"), ("tunet_tn3k", "T-UNet / TN3K"),
        ("convcap_tn3k", "卷积容量对照 / TN3K"),
    ]:
        c = cost.get(tag)
        if c is None:
            continue
        rows.append([
            label, fmt(c["params_m"], 2),
            "—" if c["train_min"] is None else fmt(c["train_min"], 1),
            fmt(c["inference_ms_per_image"], 2),
        ])
    return rows


def write_results(doc, d):
    add_heading(doc, "4 结果", 1)
    add_heading(doc, "4.1 主结果", 2)
    add_table(
        doc,
        ["数据集", "模型", "Dice", "IoU", "HD95", "参数量(M)", "ΔDice vs U-Net"],
        main_table_rows(d),
        widths=[1.6, 3.0, 1.8, 1.8, 1.8, 2.1, 3.0],
        caption="表 2  主实验结果（测试集均值；HD95 单位为像素，越低越好）",
    )
    add_figure(doc, "transformer_main_results.png", 15.5, "图 2  BUSI/TN3K 主结果：Dice 与 HD95（误差棒为标准差）")
    add_para(
        doc,
        f"在 BUSI 上，T-UNet 相对 U-Net 的 ΔDice 为 {d['delta_busi']:+.4f}；在 TN3K 上为 {d['delta_tn3k']:+.4f}。"
        f"相对前期最好的 CNN 变体 Attention U-Net，T-UNet 在 BUSI 上变化 {d['delta_att_busi']:+.4f}、"
        f"在 TN3K 上变化 {d['delta_att_tn3k']:+.4f}。"
        f"在 BUSI 上，IoU 从 {fmt(d['unet_busi']['iou'])} 变为 {fmt(d['tunet_busi']['iou'])}，"
        f"HD95 从 {fmt(d['unet_busi']['hd95'], 2)} 变为 {fmt(d['tunet_busi']['hd95'], 2)}；"
        f"在 TN3K 上，IoU 从 {fmt(d['unet_tn3k']['iou'])} 变为 {fmt(d['tunet_tn3k']['iou'])}，"
        f"HD95 从 {fmt(d['unet_tn3k']['hd95'], 2)} 变为 {fmt(d['tunet_tn3k']['hd95'], 2)}。"
        f"该结果与 H1 的关系为：{d['h1']}。需要强调的是，均值提升与逐图分布并不等价："
        f"BUSI 的中位 ΔDice 为 {d['s_busi']['median_delta_dice']:+.4f}、Wilcoxon "
        f"p={d['s_busi']['wilcoxon_dice_p']:.3g}，说明平均提升由部分病例驱动；"
        f"逐图方差与 HD95 的偏态分布必须一起看。"
    )

    add_heading(doc, "4.2 消融：深度、位置编码与容量对照", 2)
    add_table(
        doc,
        ["模型（TN3K）", "Dice", "IoU", "HD95", "参数量(M)", "训练(min)"],
        ablation_rows(d),
        widths=[4.2, 1.8, 1.8, 1.8, 2.1, 2.1],
        caption="表 3  TN3K 消融结果",
    )
    add_figure(doc, "transformer_ablation.png", 15.5, "图 3  TN3K 消融：层数、位置编码与参数匹配卷积对照")
    add_figure(doc, "transformer_ablation_curves.png", 11.5, "图 4  TN3K 消融的验证集 Dice 曲线")
    if d["cap_tn3k"] is not None:
        add_para(
            doc,
            f"参数匹配卷积对照的 TN3K Dice 为 {fmt(d['cap_tn3k']['dice'])}，T-UNet 比它高 {d['cap_diff']:+.4f}。"
            f"因此 H2 的判定为：{d['h2']}。如果差值接近 0，说明增益主要来自额外参数/深度；"
            f"如果 T-UNet 明显更高，才支持“全局注意力本身有贡献”。"
        )
    if d["one_l"] and d["four_l"]:
        add_para(
            doc,
            f"深度方面，1 层 Dice {fmt(d['one_l']['dice'])}、2 层 {fmt(d['tunet_tn3k']['dice'])}、"
            f"4 层 {fmt(d['four_l']['dice'])}；位置编码消融为 {fmt(d['no_pos']['dice']) if d['no_pos'] else '—'}。"
            f"这些对照用于判断“是否越深越好”以及“2D 位置编码是否必要”。"
        )

    add_heading(doc, "4.3 训练曲线", 2)
    add_figure(doc, "transformer_training_curves.png", 15.0, "图 5  BUSI/TN3K 验证集 Dice 曲线：U-Net vs T-UNet")
    add_para(
        doc,
        "训练曲线用于区分“模型不适合”和“训练不充分”：若 T-UNet 在验证集上更早/更高达到峰值，"
        "说明优化路径有效；若曲线持续低于 U-Net 且无收敛迹象，则更可能是归纳偏置不匹配或数据不足。"
    )


def write_analysis(doc, d):
    add_heading(doc, "5 深入分析", 1)
    add_heading(doc, "5.1 数据量条件（H1）", 2)
    add_table(
        doc,
        ["数据集", "n", "平均 ΔDice", "中位 ΔDice", "Wilcoxon p", "提升/退化/稳定"],
        paired_rows(d),
        widths=[1.8, 1.6, 2.6, 2.6, 2.6, 3.6],
        caption="表 4  逐图配对分析（提升/退化阈值 |ΔDice|>0.02）",
    )
    add_para(
        doc,
        f"BUSI 的逐图平均 ΔDice 为 {d['s_busi']['mean_delta_dice']:+.4f}（中位 {d['s_busi']['median_delta_dice']:+.4f}，"
        f"p={d['s_busi']['wilcoxon_dice_p']:.3g}），TN3K 为 {d['s_tn3k']['mean_delta_dice']:+.4f}"
        f"（中位 {d['s_tn3k']['median_delta_dice']:+.4f}，p={d['s_tn3k']['wilcoxon_dice_p']:.3g}）。"
        f"BUSI 提升/退化图像数为 {d['s_busi']['improved_002']}/{d['s_busi']['degraded_002']}，"
        f"TN3K 为 {d['s_tn3k']['improved_002']}/{d['s_tn3k']['degraded_002']}。"
        f"这与 H1 的关系为：{d['h1']}。"
    )

    add_heading(doc, "5.2 参数还是注意力（H2）", 2)
    add_para(
        doc,
        "T-UNet 与参数匹配卷积对照的差异，是区分“注意力机制”与“参数容量”的关键证据。"
        "如果两者接近，应把 T-UNet 的增益解释为容量/深度而非全局建模；如果 T-UNet 更高，"
        "才说明 token 间的全局交互带来了额外信息。结合表 3 与图 3 可以看到该差值为 "
        f"{d['cap_diff']:+.4f}，H2 判定为：{d['h2']}。"
    )

    add_heading(doc, "5.3 小结节 token 稀释（H3）", 2)
    add_table(
        doc,
        ["数据集", "面积组", "n", "平均 ΔDice", "提升/退化"],
        group_rows(d),
        widths=[1.8, 3.2, 1.6, 3.0, 3.0],
        caption="表 5  按病灶面积分组的 ΔDice（小 <1%，中 1–10%，大 ≥10%）",
    )
    add_figure(doc, "transformer_delta_vs_area_busi.png", 15.0, "图 6a  BUSI：ΔDice 与病灶面积、token 占用的关系")
    add_figure(doc, "transformer_delta_vs_area_tn3k.png", 15.0, "图 6b  TN3K：ΔDice 与病灶面积、token 占用的关系")
    add_figure(doc, "transformer_grouped_delta.png", 12.0, "图 7  按病灶面积分组的平均 ΔDice（误差棒为 SEM）")
    add_para(
        doc,
        f"TN3K 上 ΔDice 与 16×16 token 占用的 Spearman ρ={d['s_tn3k']['spearman_token_rho']:.3f}"
        f"（p={d['s_tn3k']['spearman_token_p']:.3g}），与面积占比的 ρ={d['s_tn3k']['spearman_area_rho']:.3f}"
        f"（p={d['s_tn3k']['spearman_area_p']:.3g}）；BUSI 对应为 token ρ={d['s_busi']['spearman_token_rho']:.3f}"
        f"（p={d['s_busi']['spearman_token_p']:.3g}）。H3 判定：{d['h3']}。"
        f"从机制上看，16×16 网格中每个 token 覆盖 16×16 像素，面积 1% 的病灶约 1.5 个 token，"
        f"全局注意力很容易在池化/重采样过程中稀释小目标；这是 Transformer 瓶颈的结构性限制，"
        f"也是后续改用更高分辨率 token 或多尺度 token 的直接动机。"
    )

    add_heading(doc, "5.4 注意力与错误案例", 2)
    add_figure(doc, "transformer_attention_tn3k.png", 15.5, "图 8a  TN3K 典型案例：U-Net/T-UNet 预测与瓶颈平均注意力")
    add_figure(doc, "transformer_attention_busi.png", 15.5, "图 8b  BUSI 典型案例：U-Net/T-UNet 预测与瓶颈平均注意力")
    add_para(
        doc,
        "注意力图展示的是瓶颈层各 token 接收到的平均注意力强度（按层、头平均后上采样），"
        "用于观察全局信息是否落在病灶区域，而不是因果显著性图。若注意力长期落在背景或腺体边缘，"
        "说明 16×16 分辨率下的全局交互没有对准病灶；若落在病灶但 Dice 未提升，则更可能是"
        "解码器/跳跃连接没有把瓶颈信息有效传递到边界。"
    )

    add_heading(doc, "5.5 成本与适用条件", 2)
    add_table(
        doc,
        ["模型 / 数据集", "参数量(M)", "训练(min)", "推理(ms/图)"],
        cost_rows(d),
        widths=[5.0, 2.6, 2.6, 3.0],
        caption="表 6  参数、训练与推理成本（RTX 3070，batch=1）",
    )
    add_para(
        doc,
        "Transformer 分支只增加约 5% 参数，但自注意力的顺序/矩阵运算会带来额外的训练与推理开销；"
        "在 8GB 显存上仍可运行，但若追求实时超声筛查，需要比较“增益/延迟”的性价比。"
        "基于本实验的证据，建议的使用条件是：数据量较充足、病灶尺度中等以上、评价指标重视 HD95/边界；"
        "不建议在小数据、以微小结节为主且延迟敏感的场景默认替换 CNN。"
    )


def load_micro_results():
    cmp_path = ROOT / "outputs" / "micro" / "metrics" / "micro_comparison.json"
    aud_path = ROOT / "outputs" / "micro" / "metrics" / "vae_audit.json"
    cmp = load_json(cmp_path) if cmp_path.exists() else None
    aud = load_json(aud_path) if aud_path.exists() else None
    return cmp, aud


def write_micro(doc):
    cmp, aud = load_micro_results()
    add_heading(doc, "6 微单元：生成式数据增强（已完成小规模实验）", 1)
    add_para(
        doc,
        "主单元检验“判别式结构”的收益，微单元检验“数据侧”的收益。文献上，GAN 合成样本已在肝脏病灶 CT 等任务"
        "提升 CNN 分类（Frid-Adar et al., 2018），VAE/扩散模型提供了更稳定的生成路径（Kingma & Welling, 2014;"
        "Ho et al., 2020），但超声的斑点噪声、探头差异和模糊边界使“看起来真实”不等于“对分割有用”。"
    )
    add_para(
        doc,
        "本微单元不只做 1 页方案，而是实际训练了 mask-conditioned VAE（编码器输入图像+掩膜，解码器逐尺度拼接掩膜；"
        "损失 = L1 + 0.5(1−SSIM) + β·KL），只用 BUSI 训练集 517 对数据；生成 517/1034 两档合成图像-掩膜对。"
        "下游使用统一轻量 U-Net（base=32、60 epochs、seed 42/43/44），设置五组对照：真实数据、真实×2 重复采样、"
        "真实+合成 517、真实+合成 1034、仅合成 517。关键控制是“真实×2 重复采样”：它与“真实+合成 517”具有"
        "相同的样本/epoch；只有超过这一控制，才能说明生成数据提供了新信息。"
    )
    if cmp is None:
        add_para(
            doc,
            "当前尚未生成微实验结果；完整方案与判定规则见 docs/微单元_生成式数据增强方案.docx。"
        )
        return

    labels = {
        "real": "真实数据（基线）",
        "real_repeat2": "真实×2（重复采样）",
        "real_synth517": "真实+合成 517",
        "real_synth1034": "真实+合成 1034",
        "synth517": "仅合成 517",
    }
    rows = []
    for key, label in labels.items():
        t = cmp["conditions"][key]
        if key in ("real", "real_repeat2"):
            delta, p = "—", "—"
        else:
            dd = cmp["paired_delta_dice"][key]["vs_repeat2"]
            delta = f"{dd['pooled_mean_delta']:+.4f}"
            p = f"{dd['wilcoxon_p']:.3f}"
        rows.append([
            label,
            t["samples_per_epoch"],
            f"{t['dice']['mean']:.4f}±{t['dice']['std']:.4f}",
            f"{t['hd95']['mean']:.2f}",
            delta,
            p,
        ])
    add_table(
        doc,
        ["条件", "样本/epoch", "Dice（3 seeds）", "HD95", "ΔDice vs 重复", "p"],
        rows,
        widths=[4.7, 2.0, 4.0, 1.8, 2.9, 1.5],
        font_size=8.0,
        caption="表 7  微单元下游对照（真实测试集；3 seeds 均值±标准差；Δ 为合并逐图配对均值）",
    )
    add_figure(
        doc,
        ROOT / "outputs" / "micro" / "figures" / "micro_main_results.png",
        15.2,
        "图 9  微单元五组条件的测试集 Dice 与 HD95（3 seeds 均值±标准差）",
    )
    dd = cmp["paired_delta_dice"]["real_synth1034"]["vs_repeat2"]
    lo, hi = dd["bootstrap_95ci"]
    s_only = cmp["conditions"]["synth517"]["dice"]["mean"]
    real_d = cmp["conditions"]["real"]["dice"]["mean"]
    rep_d = cmp["conditions"]["real_repeat2"]["dice"]["mean"]
    rep_gain = cmp["paired_delta_dice"]["real_repeat2"]["vs_real"]
    d517 = cmp["paired_delta_dice"]["real_synth517"]["vs_repeat2"]
    if dd["pooled_mean_delta"] > 0 and lo > 0:
        verdict = (
            f"真实+合成 1034 相对等量重复采样的 ΔDice={dd['pooled_mean_delta']:+.4f}"
            f"（95% CI {lo:+.4f}–{hi:+.4f}，p={dd['wilcoxon_p']:.4f}，"
            f"{dd['per_seed_positive']}/{len(cmp['seeds'])} 个种子方向为正），"
            "提供了生成数据优于“多看几遍真实数据”的初步证据。"
        )
    elif dd["pooled_mean_delta"] > 0:
        verdict = (
            f"真实+合成 1034 相对等量重复采样的 ΔDice={dd['pooled_mean_delta']:+.4f}"
            f"（95% CI {lo:+.4f}–{hi:+.4f}，p={dd['wilcoxon_p']:.4f}），"
            "点估计为正但置信区间跨 0，不能据此认为生成数据带来了稳定增益。"
        )
    else:
        verdict = (
            f"真实+合成 1034 相对等量重复采样的 ΔDice={dd['pooled_mean_delta']:+.4f}"
            f"（95% CI {lo:+.4f}–{hi:+.4f}，p={dd['wilcoxon_p']:.4f}），"
            "未观察到生成数据优于重复采样的证据。"
        )
    audit_txt = ""
    if aud and "reconstruction" in aud:
        r = aud["reconstruction"]
        audit_txt = (
            f"VAE 验证集重建 SSIM={r['ssim_mean']:.3f}、PSNR={r['psnr_mean']:.2f} dB；"
        )
    if aud and "synthetic" in aud:
        a = aud["synthetic"]
        audit_txt += (
            f"合成图到测试集的最近邻 SSIM 最大 {a['nn_test_ssim_max']:.3f}、"
            f"到训练集最大 {a['nn_train_ssim_max']:.3f}，未发现复制测试样本。"
        )
    add_para(
        doc,
        f"最值得单独指出的是“多看几遍真实数据”本身：真实×2 重复采样把测试 Dice 从 {real_d:.4f} "
        f"提高到 {rep_d:.4f}（ΔDice={rep_gain['pooled_mean_delta']:+.4f}，"
        f"95% CI {rep_gain['bootstrap_95ci'][0]:+.4f}–{rep_gain['bootstrap_95ci'][1]:+.4f}），"
        "说明在本实验的小预算下，增加优化步数/样本暴露就能带来明显收益。"
        f"真实+合成 517 相对等量重复采样的 ΔDice={d517['pooled_mean_delta']:+.4f}"
        f"（95% CI {d517['bootstrap_95ci'][0]:+.4f}–{d517['bootstrap_95ci'][1]:+.4f}，"
        f"p={d517['wilcoxon_p']:.4f}），1:1 混合反而低于重复采样，说明模糊合成样本会稀释真实数据。"
        + verdict
        + f"仅合成数据训练的测试 Dice={s_only:.4f}，说明当前生成分布还不能独立支撑分割。"
        + audit_txt
        + "结论应视为探索性证据：BUSI 仅 66 张测试图、缺少患者级元数据，且只训练了一个生成模型；"
        "VAE 样本偏模糊也是明确局限。完整版见 docs/微单元_生成式数据增强方案.docx。"
    )


def write_conclusion(doc, d):
    add_heading(doc, "7 结论与局限", 1)
    add_heading(doc, "7.1 结论", 2)
    add_para(
        doc,
        f"第一，Transformer 瓶颈不是“必然涨点”的模块：在本实验条件下，BUSI ΔDice={d['delta_busi']:+.4f}，"
        f"TN3K ΔDice={d['delta_tn3k']:+.4f}，H1 判定为 {d['h1']}。"
        f"第二，增益能否归因于全局注意力，取决于与参数匹配卷积对照的差值（{d['cap_diff']:+.4f}，H2：{d['h2']}）。"
        f"第三，16×16 瓶颈存在 token 稀释，小病灶可能退化（H3：{d['h3']}），这是结构层面的可解释限制。"
    )
    add_para(
        doc,
        "因此，是否使用 Transformer 瓶颈应是一个条件决策：数据量、病灶尺度、延迟预算和评价指标共同决定；"
        "把它当作默认替换 CNN 的“万能模块”缺乏证据。"
    )
    add_heading(doc, "7.2 局限", 2)
    add_para(
        doc,
        "本实验只使用单一种子（seed=42），未做多种子重复；未使用预训练权重，无法回答“预训练能否弥补小数据”；"
        "瓶颈固定为 16×16 token，未测试 8×8 或 32×32 分辨率；BUSI 测试集仅 66 张，亚组统计功效有限；"
        "BUSI 缺少患者级元数据，无法完全排除同一患者多视图带来的数据泄漏；p 值未做多重比较校正，"
        "结论应视为探索性证据。"
    )


def write_contributions(doc):
    add_heading(doc, "8 组内分工与贡献", 1)
    add_para(doc, "小组共 5 人，具体分工如下。",
             indent=False, color=COLOR_GRAY, size=9.5)
    add_table(
        doc,
        ["成员", "主要工作", "对应交付物"],
        [
            ["夏天宇",
             "主单元核心：T-UNet/卷积对照实现；BUSI/TN3K 主实验训练、评估与主结果核对",
             "models.py（T-UNet/convcap）、run_transformer.sh、2 组主实验权重与日志、表 2/图 2/图 5"],
            ["潘冉",
             "消融与统计：层数/位置编码/卷积容量对照；逐图配对、面积分组、注意力分析",
             "4 组消融 run、analyze/make_figures 脚本、表 3–5、图 3–8"],
            ["孟凡淇",
             "数据与基线：BUSI/TN3K 数据准备与划分；四组 U-Net/Attention U-Net 基线核对",
             "make_splits.py、dataset.py、data/splits、基线 summary、表 1、表 2 基线行"],
            ["郭煜",
             "微单元：mask-conditioned VAE、5 组对照 × 3 seeds、泄漏审计",
             "micro_vae.py 等 4 个脚本、run_micro_experiment.sh、微单元 DOCX/PDF、表 7/图 9"],
            ["王翰",
             "报告整合与排版；12 页 PPT、演讲备注、答辩分工与提交",
             "实验报告、transformer_ppt/、汇报 PPTX/PDF、finalize_deliverables.sh"],
        ],
        widths=[2.0, 9.0, 5.2],
        font_size=8.0,
        caption="表 8  组内分工",
    )


def write_references(doc):
    add_heading(doc, "参考文献", 1)
    refs = [
        "1. Ronneberger O, Fischer P, Brox T. U-Net: Convolutional networks for biomedical image segmentation. MICCAI, 2015: 234-241.",
        "2. Oktay O, Schlemper J, Folgoc L L, et al. Attention U-Net: Learning where to look for the pancreas. arXiv:1804.03999, 2018.",
        "3. Vaswani A, Shazeer N, Parmar N, et al. Attention is all you need. NeurIPS, 2017.",
        "4. Dosovitskiy A, Beyer L, Kolesnikov A, et al. An image is worth 16×16 words: Transformers for image recognition at scale. ICLR, 2021.",
        "5. Chen J, Lu Y, Yu Q, et al. TransUNet: Transformers make strong encoders for medical image segmentation. arXiv:2102.04306, 2021.",
        "6. Cao H, Wang Y, Chen J, et al. Swin-Unet: Unet-like pure transformer for medical image segmentation. arXiv:2105.05537, 2021.",
        "7. Touvron H, Cord M, Douze M, et al. Training data-efficient image transformers & distillation through attention. ICML, 2021.",
        "8. Raghu M, Zhang C, Kleinberg J, et al. Transfusion: Understanding transfer learning for medical imaging. NeurIPS, 2019.",
        "9. Al-Dhabyani W, Gomaa M, Khaled H, et al. Dataset of breast ultrasound images. Data in Brief, 2020, 28: 104863.",
        "10. Gong H, Chen G, Wang R, et al. Multi-task learning for thyroid nodule segmentation with thyroid region prior. ISBI, 2021.",
        "11. Isensee F, Jaeger P F, Kohl S A A, et al. nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. Nature Methods, 2021, 18: 203-211.",
        "12. Selvaraju R R, Cogswell M, Das A, et al. Grad-CAM: Visual explanations from deep networks via gradient-based localization. ICCV, 2017.",
        "13. Frid-Adar M, Diamant I, Klang E, et al. GAN-based synthetic medical image augmentation for increased CNN performance in liver lesion classification. Neurocomputing, 2018, 321: 321-331.",
        "14. Borji A. Pros and cons of GAN evaluation measures. Computer Vision and Image Understanding, 2019, 179: 41-65.",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.55)
        p.paragraph_format.first_line_indent = Cm(-0.55)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing = 1.1
        r = p.add_run(ref)
        set_run_font(r, "宋体", 8.5, False, COLOR_GRAY)


def build_report():
    d = collect()
    DOC_DIR.mkdir(parents=True, exist_ok=True)
    doc = setup_document()
    cover(doc, d)
    write_abstract(doc, d)
    write_background(doc, d)
    write_method(doc, d)
    write_settings(doc, d)
    write_results(doc, d)
    write_analysis(doc, d)
    write_micro(doc)
    write_conclusion(doc, d)
    write_contributions(doc)
    write_references(doc)
    doc.save(DOC_PATH)
    print("saved", DOC_PATH)


if __name__ == "__main__":
    build_report()

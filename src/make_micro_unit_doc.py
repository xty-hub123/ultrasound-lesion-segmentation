"""生成微单元 DOCX：生成式数据增强的文献 + 方案 + 实际小规模实验结果。

有 outputs/micro/metrics/micro_comparison.json 时写入真实结果，否则退化为
“文献 + 方案”版本。

用法:
    python src/make_micro_unit_doc.py
输出:
    docs/微单元_生成式数据增强方案.docx
"""
import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
OUT = DOCS / "微单元_生成式数据增强方案.docx"
MICRO = ROOT / "outputs" / "micro"

INK = RGBColor(0x33, 0x33, 0x33)
MUTED = RGBColor(0x6B, 0x6B, 0x6B)
ACCENT = RGBColor(0x5B, 0x6F, 0x82)
HEAD_BG = "DCE4E8"

COND_LABELS = {
    "real": "真实数据（基线）",
    "real_repeat2": "真实×2（重复采样）",
    "real_synth517": "真实+合成 517",
    "real_synth1034": "真实+合成 1034",
    "synth517": "仅合成 517",
}


def set_east_asian(style_or_run, name_cn: str, size: float, bold=False, color=INK):
    font = style_or_run.font
    font.name = "Times New Roman"
    font.size = Pt(size)
    font.bold = bold
    font.color.rgb = color
    rpr = style_or_run.element.get_or_add_rPr() if hasattr(style_or_run, "element") else None
    if rpr is not None:
        rfonts = rpr.find(qn("w:rFonts"))
        if rfonts is None:
            rfonts = OxmlElement("w:rFonts")
            rpr.append(rfonts)
        rfonts.set(qn("w:eastAsia"), name_cn)


def add_bottom_border(paragraph, color="8FA3B8", size=8):
    p = paragraph._p
    pPr = p.get_or_add_pPr()
    pbdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), str(size))
    bottom.set(qn("w:space"), "4")
    bottom.set(qn("w:color"), color)
    pbdr.append(bottom)
    pPr.append(pbdr)


def shade_cell(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def body(doc, text, size=9.3, first_indent=True, space_after=2.5, bold_prefix=None):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.12
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if first_indent:
        p.paragraph_format.first_line_indent = Pt(size * 2)
    if bold_prefix:
        r = p.add_run(bold_prefix)
        set_east_asian(r, "宋体", size, bold=True, color=ACCENT)
    r = p.add_run(text)
    set_east_asian(r, "宋体", size)
    return p


def heading(doc, text, size=10.2):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(4.5)
    p.paragraph_format.space_after = Pt(1.5)
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    set_east_asian(r, "微软雅黑", size, bold=True, color=ACCENT)
    return p


def bullet(doc, text, size=9.3, indent=0.42):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(indent)
    p.paragraph_format.first_line_indent = Cm(-0.33)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(1.2)
    p.paragraph_format.line_spacing = 1.1
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    r = p.add_run("• ")
    set_east_asian(r, "宋体", size, color=ACCENT)
    r = p.add_run(text)
    set_east_asian(r, "宋体", size)
    return p


def add_table(doc, headers, rows, widths=None, font_size=7.8, caption=None):
    if caption:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(caption)
        set_east_asian(r, "宋体", 8.2, True, MUTED)
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, header in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(1)
        r = p.add_run(header)
        set_east_asian(r, "微软雅黑", font_size, True)
        shade_cell(cell, HEAD_BG)
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            r = p.add_run(str(value))
            set_east_asian(r, "宋体", font_size)
    if widths:
        for row in table.rows:
            for i, width in enumerate(widths):
                row.cells[i].width = Cm(width)


def add_figure(doc, path, width_cm, caption):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(1)
    p.paragraph_format.keep_with_next = True
    if Path(path).exists():
        p.add_run().add_picture(str(path), width=Cm(width_cm))
    else:
        p.add_run(f"[缺少图：{path}]")
    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p2.paragraph_format.space_before = Pt(0)
    p2.paragraph_format.space_after = Pt(5)
    r = p2.add_run(caption)
    set_east_asian(r, "宋体", 8, color=MUTED)


def reference(doc, text, size=7.5):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.55)
    p.paragraph_format.first_line_indent = Cm(-0.55)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0.6)
    p.paragraph_format.line_spacing = 1.0
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r = p.add_run(text)
    set_east_asian(r, "宋体", size, color=MUTED)
    return p


def load_results():
    cmp_path = MICRO / "metrics" / "micro_comparison.json"
    aud_path = MICRO / "metrics" / "vae_audit.json"
    comp = json.loads(cmp_path.read_text(encoding="utf-8")) if cmp_path.exists() else None
    aud = json.loads(aud_path.read_text(encoding="utf-8")) if aud_path.exists() else None
    return comp, aud


def conclusion_text(comp, aud):
    if comp is None:
        return (
            "按上述判定规则，只有“真实+生成”稳定优于“真实+等量重复采样”，才认为生成数据带来真实增益；"
            "否则应如实报告负结果，并分析是生成质量不足、评价方式不当，还是数据本身不缺多样性。"
        )
    d = comp["paired_delta_dice"]
    rep = d["real_synth1034"]["vs_repeat2"]
    delta = rep["pooled_mean_delta"]
    lo, hi = rep["bootstrap_95ci"]
    p = rep["wilcoxon_p"]
    positive = rep["per_seed_positive"]
    n = len(comp["seeds"])
    real_d = comp["conditions"]["real"]["dice"]["mean"]
    rep_d = comp["conditions"]["real_repeat2"]["dice"]["mean"]
    d517 = d["real_synth517"]["vs_repeat2"]
    parts = [
        f"最值得单独指出的是“多看几遍真实数据”本身：真实×2 重复采样把测试 Dice 从 {real_d:.4f} "
        f"提高到 {rep_d:.4f}（ΔDice={d['real_repeat2']['vs_real']['pooled_mean_delta']:+.4f}），"
        "说明在本实验的小预算下，增加优化步数/样本暴露就能带来明显收益。"
    ]
    if delta > 0 and lo > 0:
        parts.append(
            f"在本实验条件下，真实+合成 1034 相对等量重复采样的 ΔDice 为 {delta:+.4f}"
            f"（95% CI {lo:+.4f}–{hi:+.4f}，p={p:.4f}，{positive}/{n} 个种子方向为正），"
            "提供了生成数据优于“多看几遍真实数据”的初步证据。"
        )
    elif delta > 0:
        parts.append(
            f"真实+合成 1034 相对等量重复采样的 ΔDice 为 {delta:+.4f}"
            f"（95% CI {lo:+.4f}–{hi:+.4f}，p={p:.4f}，{positive}/{n} 个种子方向为正），"
            "点估计为正但置信区间跨 0，不能据此认为生成数据带来了稳定增益。"
        )
    else:
        parts.append(
            f"真实+合成 1034 相对等量重复采样的 ΔDice 为 {delta:+.4f}"
            f"（95% CI {lo:+.4f}–{hi:+.4f}，p={p:.4f}），未观察到生成数据优于重复采样的证据。"
        )
    s = comp["conditions"]["synth517"]["dice"]["mean"]
    parts.append(
        f"真实+合成 517 相对等量重复采样的 ΔDice 为 {d517['pooled_mean_delta']:+.4f}"
        f"（95% CI {d517['bootstrap_95ci'][0]:+.4f}–{d517['bootstrap_95ci'][1]:+.4f}，"
        f"p={d517['wilcoxon_p']:.4f}），1:1 混合反而低于重复采样，说明模糊合成样本会稀释真实数据。"
    )
    parts.append(f"仅用合成数据训练时测试 Dice 为 {s:.4f}，说明当前生成分布还不能独立支撑分割。")
    if aud and "synthetic" in aud:
        a = aud["synthetic"]
        parts.append(
            f"泄漏审计中，合成图到测试集的最近邻 SSIM 最大为 {a['nn_test_ssim_max']:.3f}，"
            f"到训练集最近邻 SSIM 最大为 {a['nn_train_ssim_max']:.3f}；未发现复制测试图像的迹象。"
        )
    parts.append("结论应视为探索性证据：BUSI 仅 66 张测试图、缺少患者级元数据，且只训练了一个生成模型。")
    return "".join(parts)


def main():
    comp, aud = load_results()
    doc = Document()
    sec = doc.sections[0]
    sec.page_height = Cm(29.7)
    sec.page_width = Cm(21.0)
    sec.top_margin = Cm(1.6)
    sec.bottom_margin = Cm(1.4)
    sec.left_margin = Cm(1.9)
    sec.right_margin = Cm(1.9)

    style = doc.styles["Normal"]
    set_east_asian(style, "宋体", 9.3)

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(1)
    r = p.add_run("微单元：生成式数据增强在 BUSI 小样本分割中的可行性与评价风险")
    set_east_asian(r, "微软雅黑", 14.2, bold=True, color=RGBColor(0x3A, 0x4A, 0x5A))

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(
        "课程后续任务 · 单元 B 微单元（实际跑通版）  |  与主单元 C：Transformer 瓶颈 U-Net 配套"
        + ("  |  结果：outputs/micro/" if comp else "  |  当前为方案版")
    )
    set_east_asian(r, "宋体", 8.0, color=MUTED)
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run("小组成员：夏天宇、潘冉、孟凡淇、郭煜、王翰")
    set_east_asian(r, "宋体", 8.0, color=MUTED)
    add_bottom_border(p)

    heading(doc, "1. 问题")
    body(
        doc,
        "主单元回答“在相同数据与训练预算下，把全局自注意力引入 U-Net 瓶颈是否有效”；"
        "但 BUSI 训练集只有 517 张带掩膜图像，数据量本身可能是比模型结构更硬的约束。"
        "本微单元不满足于文献综述，而是实际训练一个 mask-conditioned VAE，回答："
        "用生成模型合成图像-掩膜对，能否在真实测试集上超过“简单多看几遍真实数据”？",
    )

    heading(doc, "2. 文献脉络")
    body(
        doc,
        "生成式数据增强在医学图像中有两条主线：GAN 路线（Goodfellow et al., 2014；"
        "Frid-Adar et al., 2018 在肝脏病灶 CT 上提升分类；Shin et al., 2018 用于合成与匿名化）"
        "与似然/扩散路线（Kingma & Welling, 2014；Ho et al., 2020）。超声的斑点噪声、探头/增益差异"
        "和模糊边界使“看起来真实”不等于“对分割有用”；FID 的 Inception 特征来自自然图像，"
        "在小测试集上方差很大（Borji, 2019）。因此本实验把评价重点放在真实测试集的配对指标和泄漏审计上。",
    )

    heading(doc, "3. 实验设计（相对原方案的四点改进）")
    bullet(
        doc,
        "真正跑通：训练 mask-conditioned VAE（编码器输入图像+掩膜；解码器在每个尺度拼接掩膜；"
        "损失 = L1 + 0.5(1−SSIM) + β·KL，β 线性 warmup）。只用 517 对训练数据，验证/测试集不参与生成器训练。",
    )
    bullet(
        doc,
        "关键控制：设置“真实×2 重复采样”组，样本/epoch 与“真实+合成 517”相同。只有超过这一控制，"
        "才能说明生成数据提供了新信息，而不是单纯增加优化步数。",
    )
    bullet(
        doc,
        "剂量-反应与分布检验：真实+合成 517、真实+合成 1034、仅合成 517；下游统一轻量 U-Net"
        "（base=32，60 epochs，3 seeds 42/43/44），所有条件共享同一训练/验证协议。",
    )
    bullet(
        doc,
        "泄漏与异质性审计：合成图到训练/测试集的最近邻 L2 与 SSIM；按测试病灶面积四分位报告 ΔDice；"
        "主指标为真实测试集 Dice/HD95，配对 Wilcoxon 与 bootstrap 95% CI。",
    )

    if comp is not None:
        heading(doc, "4. 结果")
        # 审计数字
        if aud and "reconstruction" in aud:
            r = aud["reconstruction"]
            body(
                doc,
                f"VAE 在 64 张验证图上的重建 SSIM 为 {r['ssim_mean']:.3f}±{r['ssim_std']:.3f}，"
                f"PSNR {r['psnr_mean']:.2f}±{r['psnr_std']:.2f} dB，L1 {r['l1_mean']:.3f}。"
                + (
                    f"合成样本到训练集/测试集最近邻的 SSIM 均值分别为 "
                    f"{aud['synthetic']['nn_train_ssim_mean']:.3f} / {aud['synthetic']['nn_test_ssim_mean']:.3f}；"
                    f"到测试集最近邻 SSIM 最大值仅 {aud['synthetic']['nn_test_ssim_max']:.3f}，"
                    "未发现复制测试样本。"
                    if "synthetic" in aud else ""
                ),
            )
        # 表
        rows = []
        table = comp["conditions"]
        deltas = comp["paired_delta_dice"]
        for key, label in COND_LABELS.items():
            t = table[key]
            if key in ("real", "real_repeat2"):
                d, p = "—", "—"
            else:
                dd = deltas[key]["vs_repeat2"]
                d = f"{dd['pooled_mean_delta']:+.4f}"
                p = f"{dd['wilcoxon_p']:.3f}"
            rows.append([
                label,
                t["samples_per_epoch"],
                f"{t['dice']['mean']:.4f}±{t['dice']['std']:.4f}",
                f"{t['hd95']['mean']:.2f}",
                d,
                p,
            ])
        add_table(
            doc,
            ["条件", "样本/epoch", "Dice（3 seeds）", "HD95", "ΔDice vs 重复", "p"],
            rows,
            widths=[4.6, 2.0, 4.0, 1.8, 2.9, 1.6],
            caption="表 1  微单元下游对照（测试集，3 seeds 均值±标准差；Δ 为合并逐图配对均值）",
        )
        add_figure(
            doc, MICRO / "figures" / "micro_main_results.png", 16.4,
            "图 1  五组条件的测试集 Dice 与 HD95（3 seeds 均值±标准差）",
        )
        if (MICRO / "figures" / "vae_samples.png").exists():
            add_figure(
                doc, MICRO / "figures" / "vae_samples.png", 16.0,
                "图 2  合成样本：上排为训练集掩膜（几何增强后），下排为 VAE 生成图像",
            )
        heading(doc, "5. 结论与局限")
        body(doc, conclusion_text(comp, aud))
        body(
            doc,
            "局限：单数据集、单生成模型、BUSI 缺少患者级标识，无法完全排除同一患者多视图造成的泄漏；"
            "轻量 U-Net 的绝对 Dice 不可与主实验 base=64 的表直接比较。复现：bash run_micro_experiment.sh。",
        )
    else:
        heading(doc, "4. 判定规则")
        body(
            doc,
            "只有“真实+生成”稳定优于“真实+等量重复采样”，且提升在不同随机种子下方向一致，"
            "才认为生成数据带来了真实增益；否则如实报告负结果，并分析是生成质量不足、评价方式不当，"
            "还是数据本身不缺多样性。",
        )
        heading(doc, "5. 主要局限")
        body(
            doc,
            "VAE 生成样本可能偏模糊；BUSI 缺少患者级元数据；66 张测试集使亚组分析的统计功效有限。"
            "这些局限也是后续工作最需要补的证据。",
        )

    heading(doc, "参考文献")
    refs = [
        "1. Frid-Adar M, Diamant I, Klang E, et al. GAN-based synthetic medical image augmentation for increased CNN performance in liver lesion classification. Neurocomputing, 2018, 321: 321-331.",
        "2. Shin H C, Tenenholtz N A, Rogers J K, et al. Medical image synthesis for data augmentation and anonymization using generative adversarial networks. SASHIMI, 2018.",
        "3. Goodfellow I, Pouget-Abadie J, Mirza M, et al. Generative adversarial nets. NeurIPS, 2014.",
        "4. Kingma D P, Welling M. Auto-encoding variational Bayes. ICLR, 2014.",
        "5. Ho J, Jain A, Abbeel P. Denoising diffusion probabilistic models. NeurIPS, 2020.",
        "6. Kazeminia S, Baur C, Kuijper A, et al. GANs for medical image analysis. Artificial Intelligence in Medicine, 2020, 109: 101938.",
        "7. Borji A. Pros and cons of GAN evaluation measures. Computer Vision and Image Understanding, 2019, 179: 41-65.",
        "8. Al-Dhabyani W, Gomaa M, Khaled H, et al. Dataset of breast ultrasound images. Data in Brief, 2020, 28: 104863.",
    ]
    for ref in refs:
        reference(doc, ref)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    print("saved", OUT)


if __name__ == "__main__":
    main()

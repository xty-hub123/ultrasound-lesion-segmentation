#!/usr/bin/env bash
# 训练完成后：汇总、分析、生成报告与 PPT 的最终交付物。
set -euo pipefail
cd "$(dirname "$0")"

if [ -n "${PYTHON:-}" ]; then
  PY="$PYTHON"
elif [ -x "$HOME/miniforge3/envs/deepcre_tpm/bin/python" ]; then
  PY="$HOME/miniforge3/envs/deepcre_tpm/bin/python"
else
  PY=python3
fi
"$PY" -c "import torch, albumentations, docx" >/dev/null 2>&1 || {
  echo "错误: $PY 缺少 torch/albumentations/python-docx；请激活 deepcre_tpm 或设置 PYTHON" >&2
  exit 1
}

TAGS="tunet_busi tunet_tn3k tunet1l_tn3k tunet4l_tn3k tunetnopos_tn3k convcap_tn3k"
for tag in $TAGS; do
  if [ ! -f "outputs/metrics/${tag}_test_summary.json" ]; then
    echo "缺少 ${tag}_test_summary.json；请先完成 run_transformer.sh 的评估阶段" >&2
    exit 1
  fi
done

echo "===== 1/4 汇总与深入分析 ====="
"$PY" src/summarize_transformer.py
"$PY" src/make_figures_transformer.py
"$PY" src/analyze_transformer.py

echo "===== 2/4 生成实验报告 ====="
"$PY" src/make_report_transformer.py
soffice --headless --convert-to pdf --outdir docs docs/Transformer瓶颈单元实验报告.docx >/dev/null 2>&1

echo "===== 3/4 生成 PPT ====="
(
  cd transformer_ppt
  "$PY" build.py
  "$PY" "$HOME/.claude/skills/academic-ppt-master/scripts/svg_to_pptx.py" . \
    -o exports/native.pptx --only native --no-merge -t none
  "$PY" merge_template.py exports/native.pptx exports/Transformer瓶颈单元汇报_merged.pptx
  "$PY" add_notes.py exports/Transformer瓶颈单元汇报_merged.pptx
  cp exports/Transformer瓶颈单元汇报_merged.pptx ../docs/Transformer瓶颈单元汇报.pptx
)
soffice --headless --convert-to pdf --outdir docs docs/Transformer瓶颈单元汇报.pptx >/dev/null 2>&1

echo "===== 4/4 微单元汇总、文档与 PDF ====="
"$PY" src/summarize_micro.py || true
"$PY" src/make_micro_unit_doc.py
soffice --headless --convert-to pdf --outdir docs docs/微单元_生成式数据增强方案.docx >/dev/null 2>&1

echo "完成。交付物："
ls -lh docs/Transformer瓶颈单元实验报告.docx docs/Transformer瓶颈单元实验报告.pdf \
       docs/Transformer瓶颈单元汇报.pptx docs/Transformer瓶颈单元汇报.pdf \
       docs/微单元_生成式数据增强方案.docx docs/微单元_生成式数据增强方案.pdf 2>/dev/null || true

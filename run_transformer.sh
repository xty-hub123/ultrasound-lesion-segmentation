#!/usr/bin/env bash
# Transformer 瓶颈实验一键复现：6 组训练 + 评估 + 汇总 + 分析。
# 用法: bash run_transformer.sh
# 说明: 建议先 conda activate deepcre_tpm；可用 PYTHON=/path/to/python 覆盖解释器。
set -euo pipefail
cd "$(dirname "$0")"

# 优先使用显式 PYTHON；否则尝试本机 deepcre_tpm 环境；最后回退 python3
if [ -n "${PYTHON:-}" ]; then
  PY="$PYTHON"
elif [ -x "$HOME/miniforge3/envs/deepcre_tpm/bin/python" ]; then
  PY="$HOME/miniforge3/envs/deepcre_tpm/bin/python"
else
  PY=python3
fi
if ! "$PY" -c "import torch, albumentations" >/dev/null 2>&1; then
  echo "错误: $PY 无法导入 torch/albumentations；请先激活 deepcre_tpm，或设置 PYTHON=/path/to/env/python" >&2
  exit 1
fi
echo "使用 Python: $PY"

LOG=outputs/logs/run_transformer.log
mkdir -p outputs/logs outputs/checkpoints outputs/metrics outputs/figures

run() {
  echo ""
  echo "===== $(date '+%F %T') | $* ====="
  "$@" 2>&1 | tee -a "$LOG"
}

# 1) 主实验：BUSI + TN3K
run "$PY" src/train.py --dataset busi --model tunet --tag tunet_busi
run "$PY" src/train.py --dataset tn3k --model tunet --tag tunet_tn3k

# 2) TN3K 消融：深度 / 位置编码 / 参数匹配卷积瓶颈
run "$PY" src/train.py --dataset tn3k --model tunet --tf-layers 1 --tag tunet1l_tn3k
run "$PY" src/train.py --dataset tn3k --model tunet --tf-layers 4 --tag tunet4l_tn3k
run "$PY" src/train.py --dataset tn3k --model tunet --no-pos-enc --tag tunetnopos_tn3k
run "$PY" src/train.py --dataset tn3k --model convcap --tag convcap_tn3k

# 3) 测试集评估
for tag in tunet_busi tunet_tn3k tunet1l_tn3k tunet4l_tn3k tunetnopos_tn3k convcap_tn3k; do
  run "$PY" src/evaluate.py --checkpoint "outputs/checkpoints/${tag}_best.pth"
done

# 4) 汇总与深入分析
run "$PY" src/summarize_transformer.py
run "$PY" src/make_figures_transformer.py
run "$PY" src/analyze_transformer.py

echo ""
echo "全部完成: $(date '+%F %T')"

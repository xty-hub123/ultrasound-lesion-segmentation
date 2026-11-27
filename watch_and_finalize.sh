#!/usr/bin/env bash
# 等待 6 组训练/评估/分析全部结束后，自动运行 finalize_deliverables.sh。
set -euo pipefail
cd "$(dirname "$0")"

TAGS="tunet_busi tunet_tn3k tunet1l_tn3k tunet4l_tn3k tunetnopos_tn3k convcap_tn3k"

while true; do
  ready=1
  for tag in $TAGS; do
    if [ ! -f "outputs/metrics/${tag}_test_summary.json" ]; then
      ready=0
      break
    fi
  done
  if [ "$ready" -eq 1 ] \
     && ! pgrep -f "[s]rc/train.py" >/dev/null \
     && ! pgrep -f "[s]rc/evaluate.py" >/dev/null \
     && ! pgrep -f "[s]ummarize_transformer.py" >/dev/null \
     && ! pgrep -f "[m]ake_figures_transformer.py" >/dev/null \
     && ! pgrep -f "[a]nalyze_transformer.py" >/dev/null; then
    break
  fi
  sleep 60
done

echo "===== $(date '+%F %T') 全部实验结束，开始生成交付物 ====="
bash finalize_deliverables.sh

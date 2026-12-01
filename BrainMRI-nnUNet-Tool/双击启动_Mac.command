#!/bin/bash
cd "$(dirname "$0")"

echo "============================================================"
echo "  正在启动：通用脑影像处理与 nnU-Net v2 训练工具 (v2.1)"
echo "============================================================"

PY_BIN=""
for candidate in \
  "/Library/Frameworks/Python.framework/Versions/Current/bin/python3" \
  /Library/Frameworks/Python.framework/Versions/*/bin/python3 \
  "/opt/homebrew/bin/python3" \
  "/usr/local/bin/python3" \
  "$HOME/anaconda3/bin/python3" \
  "$HOME/miniconda3/bin/python3" \
  "$HOME/miniforge3/bin/python3" \
  "$(command -v python3 2>/dev/null)" \
  "/usr/bin/python3"; do
  if [ -n "$candidate" ] && [ -x "$candidate" ]; then
    if "$candidate" -c "import tkinter" >/dev/null 2>&1; then
      PY_BIN="$candidate"
      break
    fi
  fi
done

if [ -z "$PY_BIN" ]; then
  echo "[错误] 未找到带 tkinter 图形界面支持的 python3。"
  read -r -p "按回车键退出..."
  exit 1
fi

echo "使用 Python: $PY_BIN"
"$PY_BIN" "$(pwd)/brainmri_nnunet_tool.py"
EXIT_CODE=$?
if [ $EXIT_CODE -ne 0 ]; then
  echo ""
  echo "[程序异常退出，退出码: $EXIT_CODE]"
  read -r -p "按回车键关闭窗口..."
fi

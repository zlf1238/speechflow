#!/usr/bin/env bash
# speechflow WSL 环境准备脚本
#
# 用法（在项目根目录或任意位置）：
#   bash tools/setup_wsl.sh
#
# 作用：
#   1. 创建 Linux 专用虚拟环境（默认在 WSL 原生文件系统）
#   2. 安装 Python 依赖
#   3. 提示前端依赖不要与 Windows 共用 node_modules
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON:-python3}"
# 默认放在 WSL 原生文件系统，避免在 /mnt/d (NTFS) 上跑 Python 环境过慢/权限怪问题。
# 如需放在项目内可执行：VENV_DIR="$ROOT/.venv-linux" bash tools/setup_wsl.sh
VENV_DIR="${VENV_DIR:-$HOME/.venvs/speechflow}"

echo "==> 项目根目录: $ROOT"
echo "==> Python: $PYTHON_BIN"
echo "==> Linux 虚拟环境: $VENV_DIR"

if [ ! -x "$VENV_DIR/bin/python" ]; then
  echo "==> 创建 Linux 虚拟环境: $VENV_DIR"
  "$PYTHON_BIN" -m venv "$VENV_DIR"
else
  echo "==> 虚拟环境已存在: $VENV_DIR"
fi

echo "==> 安装 Python 依赖"
"$VENV_DIR/bin/python" -m pip install --upgrade pip
"$VENV_DIR/bin/python" -m pip install -r requirements.txt

echo
echo "WSL Python 环境就绪。使用方式:"
echo "  source \"$VENV_DIR/bin/activate\""
echo "  python main.py"
echo
echo "注意："
echo "  - WSL 不要使用 Windows 的 .venv/（里面是 Windows Python 的 .exe/.pyd）。"
echo "  - web/frontend/node_modules 也不要 Windows/WSL 共用，请分别在两边执行 npm ci。"

if [ -d "$ROOT/web/frontend/node_modules/@esbuild/linux-x64" ]; then
  echo "  - 前端 Linux 依赖已就绪。"
else
  echo "  - 前端 Linux 依赖未安装。需要构建前端时执行："
  echo "      cd $ROOT/web/frontend && npm ci"
fi

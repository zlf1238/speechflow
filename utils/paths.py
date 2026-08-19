"""项目根目录统一定义

各模块原在各文件顶部重复 `Path(__file__).resolve().parent.parent` 计算 ROOT_DIR，
目录结构调整时需逐一修改。统一从本模块引用，文件系统边界只在此维护一处。
"""

from pathlib import Path

# 项目根目录（本模块位于 utils/ 下，向上两级即为根）
PROJECT_ROOT = Path(__file__).resolve().parent.parent
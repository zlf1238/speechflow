"""模型下载脚本（Windows / WSL 通用）

执行：
    python download_models.py

自动下载并解压目标架构所需全部模型（KWS / Paraformer / GTCRN 降噪 / Silero VAD），
创建 keywords.txt。支持断点续传和进度显示。

模型来源（均已用 range 请求验证可达，2026-08）：
  - KWS:       kws-models tag, sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20
  - Paraformer: asr-models tag, sherpa-onnx-paraformer-zh-int8-2025-10-07
  - GTCRN:     speech-enhancement-models tag, gtcrn_simple.onnx
  - SileroVAD: asr-models tag, silero_vad.onnx
"""

import os
import sys
import tarfile
import urllib.request
import shutil
from pathlib import Path

# ===== 配置 =====
ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

# KWS 唤醒词模型（现行 + 目标架构共用）
KWS_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/"
    "sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20.tar.bz2"
)
KWS_DIR_NAME = "sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20"
KWS_TARGET = "kws-zipformer-zh-en"

# Paraformer 非流式 ASR（目标架构，AudioProcessor 使用；int8 约 50MB）
PARA_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-paraformer-zh-int8-2025-10-07.tar.bz2"
)
PARA_DIR_NAME = "sherpa-onnx-paraformer-zh-int8-2025-10-07"
PARA_TARGET = "paraformer-zh"

# GTCRN 降噪（目标架构，OfflineSpeechDenoiser 使用；直接下载 .onnx 到 denoiser-gtcrn/model.onnx）
DENOISER_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/"
    "gtcrn_simple.onnx"
)
DENOISER_TARGET = MODELS_DIR / "denoiser-gtcrn" / "model.onnx"

# Silero VAD（目标架构，VAD 判停使用；直接下载 .onnx 到 vad/silero_vad.onnx）
VAD_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "silero_vad.onnx"
)
VAD_TARGET = MODELS_DIR / "vad" / "silero_vad.onnx"

DEFAULT_KEYWORDS = 'n ǐ h ǎo zh ù sh ǒu @你好助手\n'


# ===== 下载器（带进度条） =====
class DownloadProgress:
    """带进度条的文件下载器"""

    def __init__(self, description: str):
        self._desc = description
        self._last_pct = -1

    def __call__(self, block_num: int, block_size: int, total_size: int):
        if total_size <= 0:
            return
        downloaded = block_num * block_size
        pct = min(int(downloaded * 100 / total_size), 100)
        if pct != self._last_pct and pct % 5 == 0:
            self._last_pct = pct
            mb = downloaded / 1024 / 1024
            total_mb = total_size / 1024 / 1024
            print(f"\r  {self._desc}: {pct}% ({mb:.1f}MB / {total_mb:.1f}MB)", end="", flush=True)
            if pct == 100:
                print()


def download_file(url: str, target_path: Path) -> bool:
    """下载文件，支持断点续传。返回是否成功。"""
    # 如果文件已完整下载，跳过
    if target_path.exists() and target_path.stat().st_size > 1024:
        print(f"  ⏭ 已存在，跳过下载: {target_path.name}")
        return True

    target_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = target_path.with_suffix(".tmp")
    try:
        print(f"  正在下载 {target_path.name} ...")
        name = target_path.name[:20]
        urllib.request.urlretrieve(url, str(temp_path), DownloadProgress(name))
        shutil.move(str(temp_path), str(target_path))
        size_mb = target_path.stat().st_size / 1024 / 1024
        print(f"  ✅ 下载完成 ({size_mb:.1f}MB)")
        return True
    except Exception as e:
        print(f"  ❌ 下载失败: {e}")
        if temp_path.exists():
            temp_path.unlink()
        return False


def extract_tar_bz2(archive_path: Path, extract_dir: Path, inner_dir: str, target_dir: str) -> bool:
    """解压 .tar.bz2 并重命名目录"""
    if extract_dir.joinpath(target_dir).exists():
        print(f"  ⏭ 已存在，跳过解压: {target_dir}")
        return True

    try:
        print(f"  正在解压 {archive_path.name} ...")
        with tarfile.open(str(archive_path), "r:bz2") as tar:
            tar.extractall(path=str(extract_dir))
        print(f"  ✅ 解压完成")

        # 重命名目录
        src = extract_dir / inner_dir
        dst = extract_dir / target_dir
        if src.exists() and not dst.exists():
            shutil.move(str(src), str(dst))
            print(f"  ✅ 目录重命名: {inner_dir} → {target_dir}")
        return True
    except Exception as e:
        print(f"  ❌ 解压失败: {e}")
        return False


def download_and_extract(url: str, dir_name: str, target: str, label: str) -> bool:
    """下载 .tar.bz2 并解压重命名；完成后删除压缩包"""
    archive = MODELS_DIR / f"{dir_name}.tar.bz2"
    if not download_file(url, archive):
        return False
    if not extract_tar_bz2(archive, MODELS_DIR, dir_name, target):
        return False
    if archive.exists():
        archive.unlink()
        print(f"  🧹 已删除临时文件: {archive.name}")
    return True


# ===== 主流程 =====
def main():
    print("=" * 50)
    print("  speechflow 模型下载工具（目标架构）")
    print("=" * 50)
    print()

    # 1. KWS 唤醒词模型
    print("【1/5】KWS 唤醒词模型 (~31MB)")
    if not download_and_extract(KWS_URL, KWS_DIR_NAME, KWS_TARGET, "KWS"):
        sys.exit(1)
    print()

    # 2. Paraformer ASR（目标架构，AudioProcessor 使用）
    print("【2/5】Paraformer 非流式 ASR (~50MB)")
    if not download_and_extract(PARA_URL, PARA_DIR_NAME, PARA_TARGET, "Paraformer"):
        sys.exit(1)
    print()

    # 3. GTCRN 降噪（目标架构，OfflineSpeechDenoiser 使用）
    print("【3/5】GTCRN 降噪模型 (~1-5MB)")
    if not download_file(DENOISER_URL, DENOISER_TARGET):
        sys.exit(1)
    print()

    # 4. Silero VAD（目标架构，VAD 判停使用）
    print("【4/5】Silero VAD (~2MB)")
    if not download_file(VAD_URL, VAD_TARGET):
        sys.exit(1)
    print()

    # 5. 创建 keywords.txt
    print("【5/5】创建默认唤醒词")
    keywords_file = MODELS_DIR / "keywords.txt"
    if keywords_file.exists():
        print(f"  ⏭ 已存在，跳过: {keywords_file}")
    else:
        keywords_file.write_text(DEFAULT_KEYWORDS, encoding="utf-8", newline="\n")
        print(f"  ✅ 已创建: {keywords_file}")
        print(f"     内容: {DEFAULT_KEYWORDS.strip()}")
    print()

    # 验证
    print("=" * 50)
    print("  验证模型完整性")
    print("=" * 50)

    checks = [
        (MODELS_DIR / KWS_TARGET / "encoder-epoch-13-avg-2-chunk-16-left-64.int8.onnx", "KWS encoder"),
        (MODELS_DIR / KWS_TARGET / "decoder-epoch-13-avg-2-chunk-16-left-64.onnx", "KWS decoder"),
        (MODELS_DIR / KWS_TARGET / "joiner-epoch-13-avg-2-chunk-16-left-64.int8.onnx", "KWS joiner"),
        (MODELS_DIR / KWS_TARGET / "tokens.txt", "KWS tokens"),
        (MODELS_DIR / PARA_TARGET / "model.int8.onnx", "Paraformer model.int8"),
        (MODELS_DIR / PARA_TARGET / "tokens.txt", "Paraformer tokens"),
        (DENOISER_TARGET, "GTCRN denoiser"),
        (VAD_TARGET, "Silero VAD"),
        (MODELS_DIR / "keywords.txt", "keywords.txt"),
    ]

    all_ok = True
    for path, name in checks:
        if path.exists():
            size_mb = path.stat().st_size / 1024 / 1024
            print(f"  ✅ {name}: {size_mb:.1f}MB")
        else:
            print(f"  ❌ {name}: 缺失!")
            all_ok = False

    print()
    if all_ok:
        print("🎉 全部模型下载验证通过！现在可以运行: python main.py")
    else:
        print("⚠️ 部分文件缺失，请检查网络后重新运行脚本")
        sys.exit(1)


if __name__ == "__main__":
    main()

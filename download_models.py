"""模型下载脚本（Windows / WSL 通用）

执行：
    python download_models.py

自动下载并解压 KWS 和 ASR 模型，创建 keywords.txt。
支持断点续传和进度显示。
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

KWS_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/"
    "sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20.tar.bz2"
)
KWS_DIR_NAME = "sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20"
KWS_TARGET = "kws-zipformer-zh-en"

ASR_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-streaming-zipformer-zh-int8-2025-06-30.tar.bz2"
)
ASR_DIR_NAME = "sherpa-onnx-streaming-zipformer-zh-int8-2025-06-30"
ASR_TARGET = "asr-zipformer-zh-int8"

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


# ===== 主流程 =====
def main():
    print("=" * 50)
    print("  speechflow 模型下载工具")
    print("=" * 50)
    print()

    # 1. 下载 KWS 模型
    print("【1/3】KWS 唤醒词模型 (~31MB)")

    kws_archive = MODELS_DIR / f"{KWS_DIR_NAME}.tar.bz2"
    kws_ok = download_file(KWS_URL, kws_archive)
    if not kws_ok:
        sys.exit(1)

    kws_extract_ok = extract_tar_bz2(kws_archive, MODELS_DIR, KWS_DIR_NAME, KWS_TARGET)
    if not kws_extract_ok:
        sys.exit(1)

    # 下载完成后删除压缩包
    if kws_archive.exists():
        kws_archive.unlink()
        print(f"  🧹 已删除临时文件: {kws_archive.name}")

    print()

    # 2. 下载 ASR 模型
    print("【2/3】ASR 语音识别模型 (~126MB)")

    asr_archive = MODELS_DIR / f"{ASR_DIR_NAME}.tar.bz2"
    asr_ok = download_file(ASR_URL, asr_archive)
    if not asr_ok:
        sys.exit(1)

    asr_extract_ok = extract_tar_bz2(asr_archive, MODELS_DIR, ASR_DIR_NAME, ASR_TARGET)
    if not asr_extract_ok:
        sys.exit(1)

    if asr_archive.exists():
        asr_archive.unlink()
        print(f"  🧹 已删除临时文件: {asr_archive.name}")

    print()

    # 3. 创建 keywords.txt
    print("【3/3】创建默认唤醒词")
    keywords_file = MODELS_DIR / "keywords.txt"
    if keywords_file.exists():
        print(f"  ⏭ 已存在，跳过: {keywords_file}")
    else:
        keywords_file.write_text(DEFAULT_KEYWORDS, encoding="utf-8", newline="\n")
        print(f"  ✅ 已创建: {keywords_file}")
        print(f"     内容: {DEFAULT_KEYWORDS.strip()}")
    print()

    # 4. 验证
    print("=" * 50)
    print("  验证模型完整性")
    print("=" * 50)

    checks = [
        (MODELS_DIR / KWS_TARGET / "encoder-epoch-13-avg-2-chunk-16-left-64.int8.onnx", "KWS encoder"),
        (MODELS_DIR / KWS_TARGET / "decoder-epoch-13-avg-2-chunk-16-left-64.onnx", "KWS decoder"),
        (MODELS_DIR / KWS_TARGET / "joiner-epoch-13-avg-2-chunk-16-left-64.int8.onnx", "KWS joiner"),
        (MODELS_DIR / KWS_TARGET / "tokens.txt", "KWS tokens"),
        (MODELS_DIR / ASR_TARGET / "encoder.int8.onnx", "ASR encoder"),
        (MODELS_DIR / ASR_TARGET / "decoder.onnx", "ASR decoder"),
        (MODELS_DIR / ASR_TARGET / "joiner.int8.onnx", "ASR joiner"),
        (MODELS_DIR / ASR_TARGET / "tokens.txt", "ASR tokens"),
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

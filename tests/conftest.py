"""共享 pytest fixture。"""
import sys
from pathlib import Path

import pytest

# 确保仓库根目录在 sys.path，便于 import 业务模块
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def repo_root():
    """仓库根目录绝对路径。"""
    return ROOT


@pytest.fixture(scope="session")
def kws_model_dir(repo_root):
    """KWS 模型目录（如不存在则返回 None，相关用例自行 skip）。"""
    d = repo_root / "models" / "kws-zipformer-zh-en"
    return d if d.exists() else None


@pytest.fixture(scope="session")
def asr_model_dir(repo_root):
    """ASR 模型目录（如不存在则返回 None，相关用例自行 skip）。"""
    d = repo_root / "models" / "asr-zipformer-zh-int8"
    return d if d.exists() else None


@pytest.fixture(scope="session")
def kws_test_wavs(kws_model_dir):
    """KWS 测试音频目录（含 keywords.txt 与 *.wav）。"""
    if kws_model_dir is None:
        return None
    d = kws_model_dir / "test_wavs"
    return d if d.exists() else None


@pytest.fixture(scope="session")
def asr_test_wavs(asr_model_dir):
    """ASR 测试音频目录。"""
    if asr_model_dir is None:
        return None
    d = asr_model_dir / "test_wavs"
    return d if d.exists() else None

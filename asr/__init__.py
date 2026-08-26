"""ASR 语音识别模块

提供统一音频处理（AudioProcessor）与预处理策略路由（AudioRouter）能力，
基于 sherpa-onnx OfflineRecognizer，实时与文件两条路径汇聚到 transcribe()。
"""

from asr.engine import ASREngine
from asr.processor import AudioProcessor
from asr.router import AudioRouter
from asr.exceptions import DecodeError, PreprocessError

__all__ = ["ASREngine", "AudioProcessor", "AudioRouter", "DecodeError", "PreprocessError"]

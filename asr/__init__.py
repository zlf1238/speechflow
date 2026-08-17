"""ASR 语音识别模块

提供文件转写（OfflineASR）和实时转写（StreamASR，预留）能力，
基于 sherpa-onnx OnlineRecognizer，一份模型多场景共用。
"""

from asr.engine import ASREngine
from asr.offline import OfflineASR
from asr.exceptions import DecodeError, PreprocessError

__all__ = ["ASREngine", "OfflineASR", "DecodeError", "PreprocessError"]

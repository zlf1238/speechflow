"""VAD 模块：SileroVAD 封装（逐帧判定 → is_voice 布尔）

判停逻辑（静音≥2s、最短展示≥0.8s、15s 超时）在 main.py 上层实现，
本模块只负责"这一帧有没有人声"。
sherpa-onnx 1.13.4 实证：VAD 类为 VadModel（非 SileroVad），
VadModel.create(VadModelConfig(silero_vad=SileroVadModelConfig(...)))，
is_speech(samples) 直接接收 float32 样本序列并返回布尔（阈值在模型配置内）。
"""
import logging
from typing import Optional

import numpy as np

logger = logging.getLogger("vad")


def _load_silero(model_path: str, threshold: float = 0.5,
                 sample_rate: int = 16000):
    """加载 sherpa-onnx VadModel（SileroVAD）；失败抛异常（由 create_vad 捕获降级）

    threshold 传给 SileroVadModelConfig.threshold，sample_rate 传给
    VadModelConfig.sample_rate（1.13.4：sample_rate 在 VadModelConfig 层）。
    """
    import sherpa_onnx
    return sherpa_onnx.VadModel.create(
        sherpa_onnx.VadModelConfig(
            silero_vad=sherpa_onnx.SileroVadModelConfig(
                model=model_path,
                threshold=threshold,
                min_silence_duration=0.5,
                min_speech_duration=0.25,
                max_speech_duration=20.0,
                window_size=512,
            ),
            sample_rate=sample_rate,
            num_threads=1,
            provider="cpu",
        ))


class VADDetector:
    """SileroVAD 封装：process(frame) -> is_voice 布尔"""

    def __init__(self, model_path: str, sample_rate: int = 16000,
                 threshold: float = 0.5):
        self._sample_rate = sample_rate
        # threshold 传给模型配置（SileroVadModelConfig.threshold），
        # process 不再与输出比较（1.13.4 is_speech 内部已按阈值判定）
        self._threshold = threshold
        self._vad = _load_silero(model_path, threshold=self._threshold,
                                 sample_rate=self._sample_rate)
        logger.info("VAD 初始化完成: %s", model_path)

    def process(self, frame: np.ndarray) -> bool:
        """输入固定数值归一后的 float32 帧 → 是否有人声"""
        samples = frame.astype(np.float32) if frame.dtype != np.float32 else frame
        if samples.dtype == np.float32 and samples.size and abs(samples.max()) > 1.0:
            samples = samples / 32768.0
        return self._vad.is_speech(samples)  # 1.13.4：is_speech(samples) -> bool

    def reset(self):
        """重置内部状态（1.13.4 VadModel.reset 存在）"""
        self._vad.reset()


def create_vad(model_path: str) -> Optional[VADDetector]:
    """创建 VAD；模型缺失/加载失败返回 None（上层降级回能量检测）"""
    try:
        return VADDetector(model_path)
    except Exception as e:
        logger.warning("VAD 加载失败，降级回能量检测: %s", e)
        return None

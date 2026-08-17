"""麦克风捕获模块：使用 sounddevice 从第一个可用设备捕获音频"""

import logging
import time
from typing import Callable, Optional

import numpy as np
import sounddevice as sd

logger = logging.getLogger("wakeflow.capture")


class AudioCaptureError(Exception):
    """麦克风捕获相关异常"""
    pass


class AudioCapture:
    """麦克风音频捕获器

    自动选择第一个可用输入设备，以回调模式持续捕获音频。
    """

    def __init__(self, sample_rate: int = 16000, channels: int = 1,
                 callback: Optional[Callable[[np.ndarray], None]] = None,
                 max_retries: int = 10, device: Optional[int] = None):
        """初始化音频捕获器

        参数:
            sample_rate: 采样率（Hz）
            channels: 声道数
            callback: 每帧回调函数，参数为 int16 numpy 数组
            max_retries: 最大重连尝试次数
            device: 音频设备 ID，None=自动选择
        """
        self.sample_rate = sample_rate
        self.channels = channels
        self.callback = callback
        self.max_retries = max_retries
        self.device = device
        self._stream: Optional[sd.InputStream] = None
        self._running = False

    def start(self):
        """启动音频捕获

        异常:
            AudioCaptureError: 无可用的音频输入设备或启动失败
        """
        # 优先使用配置指定的设备
        if self.device is not None:
            try:
                dev_info = sd.query_devices(self.device)
                if dev_info["max_input_channels"] > 0:
                    device = {"index": self.device, "name": dev_info["name"]}
                else:
                    logger.warning("配置设备 %d 无输入通道，回退到自动选择", self.device)
                    device = self._find_device()
            except Exception as e:
                logger.warning("配置设备 %d 无效: %s，回退到自动选择", self.device, e)
                device = self._find_device()
        else:
            device = self._find_device()

        if device is None:
            raise AudioCaptureError("未找到可用的音频输入设备")

        logger.info("使用音频设备: %s (ID=%s)", device["name"], device["index"])

        def _callback(indata: np.ndarray, frames: int, time_info, status):
            """sounddevice 内部回调"""
            if status:
                logger.warning("音频流状态: %s", status)
            if self.callback and self._running:
                self.callback(indata[:, 0].copy())  # 取单声道

        self._stream = sd.InputStream(
            device=device["index"],
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="int16",
            blocksize=int(self.sample_rate * 0.08),  # 80ms 每帧
            callback=_callback,
        )
        self._stream.start()
        self._running = True
        logger.info("音频捕获已启动")

    def stop(self):
        """停止音频捕获"""
        self._running = False
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        logger.info("音频捕获已停止")

    def _find_device(self) -> Optional[dict]:
        """查找第一个可用的物理音频输入设备

        跳过 "Microsoft 声音映射器" 等虚拟设备，优先选择物理麦克风。
        """
        devices = sd.query_devices()
        # 黑名单：虚拟设备名称关键词
        skip_keywords = ["声音映射器", "Sound Mapper", "主声音捕获"]

        # 第一遍：找物理设备
        best = None
        for i, dev in enumerate(devices):
            name = dev["name"]
            if dev["max_input_channels"] > 0:
                # 跳过虚拟设备
                if any(k in name for k in skip_keywords):
                    continue
                if best is None:
                    best = {"index": i, "name": name}

        # 第二遍：如果没找到物理设备，回退到第一个可用设备
        if best is None:
            for i, dev in enumerate(devices):
                if dev["max_input_channels"] > 0:
                    best = {"index": i, "name": dev["name"]}
                    break

        return best

    def wait_for_device(self, retry_interval: float = 5.0) -> bool:
        """等待设备可用（自动重连）

        当设备被拔出或不可用时，持续重试直到可用或达到最大重试次数。

        参数:
            retry_interval: 重试间隔（秒）

        返回:
            True=重连成功, False=重试耗尽
        """
        for attempt in range(self.max_retries):
            device = self._find_device()
            if device is not None:
                try:
                    self.start()
                    return True
                except AudioCaptureError as e:
                    logger.warning("重连失败 (第 %d 次): %s", attempt + 1, e)

            # 指数退避，但不超过 30 秒
            wait = min(retry_interval * (2 ** attempt), 30)
            logger.info("等待 %d 秒后重试...", int(wait))
            time.sleep(wait)

        logger.error("设备重连失败，已耗尽重试次数")
        return False

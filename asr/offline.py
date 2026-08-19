"""OfflineASR：薄封装层，委托 ASREngine.transcribe_bytes

不持有模型，仅作为 web/server.py 的注入对象。
asr=None 时 POST /api/transcribe 返回 503。
"""

import logging
from typing import Optional

from asr.engine import ASREngine

logger = logging.getLogger("asr.offline")


class OfflineASR:
    """文件转写薄封装

    委托 ASREngine，签名对齐需求 §3.1。
    实时路径与热词热更新的公开接口也在此委托，main.py 无需跨层访问
    `_asr._engine.<private>`（历史版本直接跨层，见 FIX-18）。
    """

    def __init__(self, engine: ASREngine):
        self._engine = engine
        logger.info("OfflineASR 已初始化")

    def transcribe_bytes(
        self,
        raw: bytes,
        preprocess: str = "auto",
        source: str = "web",
        keep: bool = False,
        original_name: str = "unknown",
    ) -> dict:
        """转写音频文件

        参数:
            raw: 上传文件的原始字节流
            preprocess: 预处理级别（auto/l0/l0l1/none）
            source: 调用方标识（web/service）
            keep: 是否保存原始文件到 uploads/
            original_name: 原始文件名

        返回:
            {text, duration, segments, preprocess_applied}
        """
        return self._engine.transcribe_bytes(
            raw=raw,
            preprocess=preprocess,
            source=source,
            keep=keep,
            original_name=original_name,
        )

    # ── 实时转写路径（历史版本由 main.py 直接跨层访问 _engine.<private>）──

    def create_stream(self):
        """创建实时转写 stream（绑定当前 recognizer 快照，热词热更新安全）"""
        return self._engine.create_stream()

    def feed_stream(self, stream, pcm_chunk) -> str:
        """向实时 stream 喂入 PCM 并取部分识别结果"""
        return self._engine.feed_stream(stream, pcm_chunk)

    def finalize_stream(self, stream) -> str:
        """结束实时识别并取最终文本（同时注销活跃 stream）"""
        return self._engine.finalize_stream(stream)

    def add_punctuation(self, text: str) -> str:
        """标点恢复（不可用时原样返回）"""
        return self._engine.add_punctuation(text)

    def reload_hotwords(self) -> bool:
        """热词热更新（双缓冲原子替换 recognizer；无活跃 stream 时执行）"""
        return self._engine.reload_hotwords()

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

    委托 ASREngine.transcribe_bytes，签名对齐需求 §3.1。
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

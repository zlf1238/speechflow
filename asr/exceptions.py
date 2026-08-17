"""ASR 异常类定义"""


class DecodeError(Exception):
    """音频解码失败

    文件损坏、格式合法但解码异常时抛出。
    上层 web/server.py 映射为 HTTP 400。
    """
    pass


class PreprocessError(Exception):
    """预处理层失败

    L0/L1 预处理异常时抛出（降级容错时仅打 warning 不抛此异常）。
    """
    pass

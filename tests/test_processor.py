"""AudioProcessor 核心流水线测试（模型用 stub 替代）"""
import numpy as np
import pytest


class StubStream:
    """实现 _recognize 所需接口的桩流（accept_waveform/decode_stream/get_result）"""
    def accept_waveform(self, *args, **kwargs):
        pass

    def decode_stream(self, *args, **kwargs):
        pass

    def get_result(self, *args, **kwargs):
        return "你好世界"


class StubRecognizer:
    def create_stream(self):
        return StubStream()

    def decode_stream(self, stream):
        pass

    def get_result(self, stream):
        return "你好世界"


class StubPunct:
    def add_punctuation(self, text):
        return text + "。"


@pytest.fixture
def processor(monkeypatch):
    import asr.processor as p
    # 替换模型构造，避免加载真实模型
    # （控制器裁决：patch 目标是类方法，必须 patch p.AudioProcessor 而非模块 p，
    #   否则 stub 不生效、测试会真实加载缺失模型而失败）
    monkeypatch.setattr(p.AudioProcessor, "_create_recognizer", lambda self: StubRecognizer())
    # _create_punct(self, punct_model_path) 接收 2 参；stub lambda 需容纳可选参数，
    # 否则 TypeError（简报 stub 参数笔误，此处为最小修复）
    monkeypatch.setattr(p.AudioProcessor, "_create_punct",
                        lambda self, punct_model_path=None: StubPunct())
    return p.AudioProcessor(model_dir="models/paraformer-zh")


def test_transcribe_normalizes_and_recognizes(processor):
    # 44.1kHz 立体声 int16 → 应被标准化为 16kHz 单声道再识别
    sr = 44100
    t = np.arange(int(0.1 * sr))
    stereo = np.stack([t.astype(np.float32), t.astype(np.float32)], axis=1)
    pcm = (stereo / 32768 * 32767).astype(np.int16)
    result = processor.transcribe(pcm, sr)
    assert result["text"] == "你好世界。"
    assert result["preprocess_applied"] == "l0"
    assert isinstance(result["duration"], float)


def test_transcribe_normalize_false_skips_standardization(processor):
    pcm = np.zeros(1600, dtype=np.int16)
    result = processor.transcribe(pcm, 16000, normalize=False)
    assert result["preprocess_applied"] == "none"


def test_transcribe_bytes_decodes_and_returns_model_applied(processor, monkeypatch):
    import asr.processor as p
    # stub 解码：返回 1s 16kHz 单声道静音
    monkeypatch.setattr(p, "_decode_audio",
                        lambda raw: (np.zeros(16000, dtype=np.int16), 16000))
    result = processor.transcribe_bytes(b"fake-mp3", preprocess="auto",
                                        source="web", keep=False)
    assert result["text"] == "你好世界。"
    assert result["model_applied"] == "standard"

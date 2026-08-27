"""AudioProcessor 核心流水线测试（模型用 stub 替代）"""
import numpy as np
import pytest


class StubStream:
    """实现 _recognize 所需接口的桩流（accept_waveform/decode_stream/result）"""
    def __init__(self):
        # 1.13.4：结果在 stream.result（无 get_result 方法）
        self.result = type("R", (), {"text": "你好世界"})()

    def accept_waveform(self, *args, **kwargs):
        pass

    def decode_stream(self, *args, **kwargs):
        pass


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


def test_denoiser_init_failure_degrades_to_none(processor, monkeypatch):
    """GTCRN 模型缺失时 _denoiser 应为 None（降级），transcribe 不崩溃"""
    import asr.processor as p

    class FakeRecognizer:
        # 最小修正（简报 create_stream 返回 object() 无 accept_waveform 方法，
        # 复用 StubStream 以满足 _recognize 的 stream 接口）
        def create_stream(self):
            return StubStream()

        def decode_stream(self, s):
            pass

        def get_result(self, s):
            return "测试"

    monkeypatch.setattr(p.AudioProcessor, "_create_recognizer",
                        lambda self: FakeRecognizer())
    # 最小修正（简报 lambda self: None 不接收 punct_model_path 参数，
    # __init__ 调用 _create_punct(punct_model_path) 会 TypeError）
    monkeypatch.setattr(p.AudioProcessor, "_create_punct",
                        lambda self, punct_model_path=None: None)
    # 模拟 denoiser 加载抛异常
    def boom(self):
        raise RuntimeError("denoiser model missing")
    monkeypatch.setattr(p.AudioProcessor, "_create_denoiser", boom)
    ap = p.AudioProcessor(model_dir="models/paraformer-zh",
                          denoiser_model="models/denoiser-gtcrn/model.onnx")
    assert ap._denoiser is None
    result = ap.transcribe(np.zeros(1600, dtype=np.int16), 16000)
    assert result["text"] == "你好世界"  # StubStream.result.text 默认值


def test_transcribe_enhanced_applies_bpf_medfilt(monkeypatch):
    import asr.processor as p
    calls = []

    def spy(pcm, sr):
        calls.append(pcm)
        return pcm  # 裁决 B：不调真实 enhanced_preprocess（无 scipy 环境可跑，测试意图不变）
    monkeypatch.setattr(p.AudioProcessor, "_import_enhanced", lambda self: spy)

    # 用简单 stub recognizer + 关闭降噪
    class FakeRec:
        # 最小修正（简报 create_stream 返回 object() 无 accept_waveform 方法，
        # 复用 StubStream 以满足 _recognize 的 stream 接口；简报 processor_factory
        # fixture 不存在，测试自包含 stub 故去掉该参数）
        def create_stream(self): return StubStream()
        def decode_stream(self, s): pass
        def get_result(self, s): return "增强测试"
    monkeypatch.setattr(p.AudioProcessor, "_create_recognizer", lambda self: FakeRec())
    # 最小修正（简报 lambda self: None 不接收 punct_model_path 参数，
    # __init__ 调用 _create_punct(punct_model_path) 会 TypeError）
    monkeypatch.setattr(p.AudioProcessor, "_create_punct",
                        lambda self, punct_model_path=None: None)
    ap = p.AudioProcessor(model_dir="models/paraformer-zh")
    result = ap.transcribe(np.zeros(16000, dtype=np.int16), 16000, enhanced=True)
    assert result["preprocess_applied"] == "l0+enhanced"
    assert len(calls) == 1


class FakeDenoiser:
    """记录调用的假降噪器（返回原样 samples）"""
    def __init__(self):
        self.calls = 0

    def run(self, pcm, sr):
        self.calls += 1
        return type("D", (), {"samples": list(pcm.astype(np.float32))})()


@pytest.fixture
def processor_with_denoiser(monkeypatch):
    """带假降噪器的 AudioProcessor（recognizer/punct stub）"""
    import asr.processor as p
    monkeypatch.setattr(p.AudioProcessor, "_create_recognizer", lambda self: StubRecognizer())
    monkeypatch.setattr(p.AudioProcessor, "_create_punct",
                        lambda self, punct_model_path=None: StubPunct())
    ap = p.AudioProcessor(model_dir="models/paraformer-zh",
                          denoiser_model="models/denoiser-gtcrn/model.onnx")
    ap._denoiser = FakeDenoiser()
    return ap


def test_denoise_disabled_by_default(processor_with_denoiser):
    ap = processor_with_denoiser
    ap.transcribe(np.zeros(16000, dtype=np.int16), 16000)
    assert ap._denoiser.calls == 0


def test_denoise_enabled_config(monkeypatch):
    import asr.processor as p
    monkeypatch.setattr(p.AudioProcessor, "_create_recognizer", lambda self: StubRecognizer())
    monkeypatch.setattr(p.AudioProcessor, "_create_punct",
                        lambda self, punct_model_path=None: StubPunct())
    ap = p.AudioProcessor(model_dir="models/paraformer-zh",
                          denoiser_model="models/denoiser-gtcrn/model.onnx",
                          denoise_enabled=True)
    ap._denoiser = FakeDenoiser()
    ap.transcribe(np.zeros(16000, dtype=np.int16), 16000)
    assert ap._denoiser.calls == 1


def test_denoise_param_overrides_config(processor_with_denoiser):
    ap = processor_with_denoiser  # denoise_enabled=False
    ap.transcribe(np.zeros(16000, dtype=np.int16), 16000, denoise=True)
    assert ap._denoiser.calls == 1


def test_enhanced_forces_denoise(processor_with_denoiser):
    ap = processor_with_denoiser  # denoise_enabled=False
    ap.transcribe(np.zeros(16000, dtype=np.int16), 16000, enhanced=True)
    assert ap._denoiser.calls == 1


def test_denoise_not_applied_when_normalize_false(processor_with_denoiser):
    """normalize=False 时降噪跳过（输入契约不满足），即使 denoise 强制"""
    ap = processor_with_denoiser
    ap.transcribe(np.zeros(16000, dtype=np.int16), 16000, denoise=True, normalize=False)
    assert ap._denoiser.calls == 0

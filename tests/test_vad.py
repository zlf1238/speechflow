"""VAD 封装测试：逐帧判定 → is_voice 布尔；模型缺失降级"""
import numpy as np
import pytest


def test_create_vad_missing_model_returns_none(monkeypatch):
    import vad
    monkeypatch.setattr(vad, "_load_silero", lambda path: (_ for _ in ()).throw(RuntimeError("no model")))
    assert vad.create_vad("models/vad/does_not_exist.onnx") is None


def test_vad_process_returns_bool():
    import vad
    class FakeVadModel:
        """模拟 sherpa-onnx VadModel：is_speech(samples) 返回布尔（1.13.4 实证 API）"""
        def __init__(self):
            self.val = True
        def is_speech(self, samples):
            return self.val
    v = vad.VADDetector.__new__(vad.VADDetector)
    v._vad = FakeVadModel()
    assert v.process(np.zeros(1280, dtype=np.float32)) is True
    v._vad.val = False
    assert v.process(np.zeros(1280, dtype=np.float32)) is False

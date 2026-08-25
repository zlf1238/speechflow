"""AudioRouter 路由决策测试"""
import numpy as np
import pytest

from asr.router import AudioRouter, RoutingResult


def test_mic_always_realtime():
    router = AudioRouter()
    r = router.route(source="mic", model="enhanced")  # mic 忽略 model
    assert r.enhanced is False
    assert r.model_applied == "standard"


def test_file_standard():
    router = AudioRouter()
    r = router.route(source="file", model="standard")
    assert r.enhanced is False
    assert r.model_applied == "standard"


def test_file_enhanced_forced():
    router = AudioRouter()
    r = router.route(source="file", model="enhanced")
    assert r.enhanced is True
    assert r.model_applied == "enhanced"


def test_file_auto_low_snr_chooses_enhanced(monkeypatch):
    router = AudioRouter(snr_threshold=15.0)
    # SNR 分析返回低值（高噪声）→ 增强链路
    monkeypatch.setattr("asr.router.estimate_snr_db", lambda pcm, sr: 5.0)
    r = router.route(source="file", model="auto", pcm=np.zeros(1600, dtype=np.int16))
    assert r.enhanced is True


def test_file_auto_high_snr_chooses_standard(monkeypatch):
    router = AudioRouter(snr_threshold=15.0)
    monkeypatch.setattr("asr.router.estimate_snr_db", lambda pcm, sr: 25.0)
    r = router.route(source="file", model="auto", pcm=np.zeros(1600, dtype=np.int16))
    assert r.enhanced is False


def test_invalid_model_falls_back_to_default_auto(monkeypatch):
    """非法 model → 回退 default_model（默认 auto）→ 高 SNR → standard"""
    router = AudioRouter()
    monkeypatch.setattr("asr.router.estimate_snr_db", lambda pcm, sr: 25.0)
    r = router.route(source="file", model="bogus", pcm=np.zeros(1600, dtype=np.int16))
    assert r.model_applied == "standard"


def test_invalid_model_falls_back_to_default_enhanced():
    """非法 model → 回退 default_model="enhanced"（裁决补充）"""
    router = AudioRouter(default_model="enhanced")
    r = router.route(source="file", model="bogus")
    assert r.enhanced is True
    assert r.model_applied == "enhanced"


def test_snr_disabled_auto_falls_back_to_standard():
    """snr_analysis_enabled=False + auto → 直接 standard（决策闭环，技术设计 §3.8.3）"""
    router = AudioRouter(snr_analysis_enabled=False)
    r = router.route(source="file", model="auto", pcm=np.zeros(1600, dtype=np.int16))
    assert r.enhanced is False
    assert r.model_applied == "standard"


def test_snr_failure_falls_back_to_standard(monkeypatch):
    router = AudioRouter()
    def boom(pcm, sr):
        raise ValueError("pcm empty")
    monkeypatch.setattr("asr.router.estimate_snr_db", boom)
    r = router.route(source="file", model="auto", pcm=None)
    assert r.enhanced is False

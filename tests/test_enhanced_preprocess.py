"""增强级预处理测试：BPF + MEDFILT"""
import numpy as np
import pytest

scipy = pytest.importorskip("scipy")  # scipy 缺失时整文件 skip（增强级依赖）

from asr.preprocess import enhanced_preprocess, estimate_snr_db


def test_enhanced_preprocess_preserves_length_and_mono():
    pcm = (np.random.randn(16000) * 0.1).astype(np.float32)  # 1s @16kHz 单声道 float32 [-1,1]
    out = enhanced_preprocess(pcm, 16000)
    assert out.shape == pcm.shape
    assert out.dtype == np.float32  # 契约：输出 float32 [-1,1]（与标准化链路一致）


def test_enhanced_preprocess_rejects_non_16k():
    pcm = np.zeros(8000, dtype=np.int16)
    with pytest.raises(ValueError):
        enhanced_preprocess(pcm, 8000)  # 非 16kHz 拒绝（防参数错位）


def test_enhanced_preprocess_rejects_stereo():
    pcm = np.zeros((1600, 2), dtype=np.int16)
    with pytest.raises(ValueError):
        enhanced_preprocess(pcm, 16000)  # 非单声道拒绝


def test_estimate_snr_db_clean_audio_high():
    # 前 0.5s 静音 + 后 0.5s 高能量信号 → SNR 应较高
    pcm = np.zeros(16000, dtype=np.float32)
    pcm[8000:] = 0.5
    snr = estimate_snr_db(pcm, 16000)
    assert snr > 10


def test_estimate_snr_db_noisy_low():
    # 全程均匀噪声 → SNR 应较低
    rng = np.random.default_rng(0)
    pcm = (rng.standard_normal(16000) * 0.1).astype(np.float32)
    snr = estimate_snr_db(pcm, 16000)
    assert snr < 10

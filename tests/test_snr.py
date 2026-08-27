"""estimate_snr_db 修复后测试：低分位数噪声基底"""
import numpy as np

from asr.preprocess import estimate_snr_db


def _sine(sr=16000, sec=2.0, freq=440.0, amp=0.1):
    """0.5s 正弦 + 1.5s 静音（模拟"语音+停顿"结构；纯正弦无静音帧会使
    分位数噪声估计把信号当噪声，故测试样本必须含静音段）"""
    n = int(sr * sec)
    t = np.arange(n) / sr
    sig = amp * np.sin(2 * np.pi * freq * t)
    sig[int(sr * 0.5):] = 0.0
    return sig.astype(np.float32)


def _add_noise(clean, noise_amp):
    rng = np.random.default_rng(7)
    noise = (rng.standard_normal(len(clean)) * noise_amp).astype(np.float32)
    return (clean + noise).astype(np.float32)


def test_clean_sine_high_snr():
    snr = estimate_snr_db(_sine(), 16000)
    assert snr > 20.0, f"干净正弦（含静音段）应高 SNR，实际 {snr:.1f}dB"


def test_noisy_sine_low_snr():
    clean = _sine()
    noisy = _add_noise(clean, noise_amp=0.05)  # 噪声 RMS 0.05，信号 RMS 0.05
    snr = estimate_snr_db(noisy, 16000)
    assert snr < 15.0, f"强噪正弦应低 SNR，实际 {snr:.1f}dB"


def test_snr_monotonic_with_noise_level():
    clean = _sine()
    snrs = [estimate_snr_db(_add_noise(clean, a), 16000) for a in (0.001, 0.01, 0.05)]
    assert snrs[0] > snrs[1] > snrs[2], f"SNR 应随噪声强度单调递减: {snrs}"


def test_int16_input_handled():
    """int16 输入（解码后原始 PCM）应正确处理"""
    clean = _sine()
    pcm16 = (clean * 32767).astype(np.int16)
    snr = estimate_snr_db(pcm16, 16000)
    assert snr > 20.0


def test_short_input_no_crash():
    """<20ms 短输入不崩溃，按高 SNR 处理（与空输入一致返回 inf）"""
    assert estimate_snr_db(np.zeros(100, dtype=np.int16), 16000) == float("inf")

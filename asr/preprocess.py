"""音频预处理层：增强级预处理（BPF+MEDFILT）+ SNR 估算

仅作用于文件转写增强链路（REQ-2.7/2.8）：由 AudioProcessor `transcribe(enhanced=True)`
内部调用（标准化与 GTCRN 降噪之后），不进入实时转写（REQ-2.2）路径。

历史说明：早期 L0 基础归一 + L1 noisereduce 降噪已随目标架构移除——
L0 标准化并入 AudioProcessor（`asr/processor.py _normalize_pcm`），
降噪统一为 GTCRN（OfflineSpeechDenoiser），本模块仅保留增强级与 SNR 估算。
"""

import logging
import numpy as np

logger = logging.getLogger("asr.preprocess")


def enhanced_preprocess(pcm: np.ndarray, sr: int) -> np.ndarray:
    """增强级处理：BPF → MEDFILT（输入须为标准化后 float32 [-1,1] 16kHz 单声道，输出同格式）"""
    if sr != 16000:
        raise ValueError(f"enhanced_preprocess 要求 16kHz，收到 {sr}（防滤波器参数错位）")
    if pcm.ndim > 1:
        raise ValueError("enhanced_preprocess 要求单声道")
    # scipy 延迟导入：缺失时抛 ImportError，由上层 AudioProcessor 捕获按降级表跳过增强级
    try:
        from scipy import signal
    except ImportError as e:
        raise ImportError("scipy 未安装，增强级不可用（技术设计 §3.7 降级表）") from e
    # 1. 带通滤波：300Hz-3.4kHz FIR（按 16kHz 采样率设计）
    bpf = signal.firwin(101, [300, 3400], fs=16000, pass_zero=False)
    filtered = signal.lfilter(bpf, 1.0, pcm.astype(np.float64))
    # 2. 脉冲噪声抑制：中值滤波（窗口 5，约 0.31ms @16kHz）
    filtered = signal.medfilt(filtered, kernel_size=5)
    # 契约：输出与上游标准化链路一致为 float32 [-1,1]（§3.7）
    return np.clip(filtered, -1.0, 1.0).astype(np.float32)


def estimate_snr_db(pcm: np.ndarray, sr: int) -> float:
    """估算信噪比（dB）：整段帧 RMS 低分位数作噪声基底，能量相减

    2026-08 修复：原实现取"前 0.5s 作噪声基底"，真实音频开头即语音导致
    SNR 严重失真（正常样本被算成 -63dB）。改为分帧（20ms）后取整段
    帧 RMS 的 10% 分位数作为噪声电平估计，对"开头即语音/音乐"鲁棒。
    """
    if len(pcm) == 0:
        return float("inf")
    x = pcm.astype(np.float32)
    if x.dtype == np.float32 and (abs(x.max()) <= 1.0 if x.size else True):
        pass  # 已是 [-1,1]
    else:
        x = x / 32768.0
    frame_len = max(int(0.02 * sr), 1)          # 20ms 帧
    if len(x) < frame_len:
        return 40.0  # 短输入无噪声基底可估计，按高 SNR 处理（与防病态一致）
    n_frames = max(len(x) // frame_len, 1)
    frames = x[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-9)
    noise_rms = float(np.percentile(frame_rms, 10))  # 低分位帧 = 噪声基底
    total_rms = float(np.sqrt(np.mean(x ** 2) + 1e-9))
    if noise_rms >= total_rms:
        # 无噪声基底（分位数估计≈整段能量，如纯信号）：按高 SNR 处理，防病态
        return 40.0
    signal_rms = float(np.sqrt(max(total_rms ** 2 - noise_rms ** 2, 1e-9)))
    return 20.0 * np.log10(signal_rms / noise_rms)

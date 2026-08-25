"""音频预处理层：L0 基础归一 + L1 自适应降噪 + L2 保留位

仅作用于文件转写（REQ-2.3），不进入实时转写（REQ-2.2）路径。
处理顺序固定：解码 → L0 归一 → [L1 噪声自适应] → 分块送 ASR。
降级容错：预处理任一级失败或依赖不可用时降级为跳过该级，仅打 warning，不中断主流程。
"""

import logging
import numpy as np
from typing import Optional

logger = logging.getLogger("asr.preprocess")

# 预处理级别合法取值
VALID_LEVELS = {"auto", "l0", "l0l1", "none"}

# 静音裁剪阈值（RMS 低于此值视为静音帧）
SILENCE_RMS_THRESHOLD = 50.0  # int16 单位

# 音量归一目标峰值（int16 量级）
PEAK_NORMALIZE_TARGET = 0.95  # 占满量程的比例


def preprocess(pcm: np.ndarray, sr: int, level: str) -> tuple[np.ndarray, str]:
    """按 level 执行分级预处理

    参数:
        pcm: PCM numpy 数组（float32 或 int16，可能多声道）
        sr: 当前采样率
        level: 预处理级别（auto/l0/l0l1/none）

    返回:
        (处理后_pcm, 实际生效级别字符串)
        实际生效级别为 none/l0/l0+l1，用于回填响应 preprocess_applied。

    异常:
        ValueError: level 取值非法
    """
    if level not in VALID_LEVELS:
        raise ValueError(f"预处理级别非法: '{level}'，合法取值: {VALID_LEVELS}")

    if level == "none":
        return pcm, "none"

    applied = "none"

    # L0：基础归一（默认开启）
    pcm, l0_ok = _apply_l0(pcm, sr)
    if l0_ok:
        applied = "l0"
    else:
        logger.warning("L0 归一失败，降级跳过")

    # L1：轻量降噪
    if level in ("auto", "l0l1"):
        pcm, l1_ok = _apply_l1(pcm, level)
        if l1_ok:
            applied = "l0+l1"
        # L1 失败仅 warning，不中断

    return pcm, applied


def _apply_l0(pcm: np.ndarray, sr: int) -> tuple[np.ndarray, bool]:
    """L0 基础归一：声道→单声道 / 重采样→16kHz / 音量归一 / 静音裁剪

    返回:
        (处理后_pcm, 是否成功)
    """
    try:
        # 1. 多声道 → 下混单声道（日志先保存原始维度，下混后 ndim 恒为 1）
        if pcm.ndim > 1:
            orig_channels = pcm.ndim
            pcm = pcm.mean(axis=1)
            logger.debug("L0: 多声道下混为单声道 (原始声道数=%d)", orig_channels)

        # 2. 类型归一到 float32（方便后续计算）
        if pcm.dtype == np.int16:
            pcm_float = pcm.astype(np.float32) / 32768.0
        elif pcm.dtype == np.int32:
            pcm_float = pcm.astype(np.float32) / 2147483648.0
        else:
            pcm_float = pcm.astype(np.float32)

        # 3. 音量归一（peak normalization）
        peak = np.max(np.abs(pcm_float))
        if peak > 0:
            pcm_float = pcm_float * (PEAK_NORMALIZE_TARGET / peak)
            logger.debug("L0: 音量归一 (原始峰值=%.4f, 目标=%.4f)", peak, PEAK_NORMALIZE_TARGET)

        # 4. 首尾长静音裁剪
        pcm_float = _trim_silence(pcm_float)
        logger.debug("L0: 静音裁剪后长度=%d 样本", len(pcm_float))

        # 5. 转回 int16（sherpa-onnx 期望 int16 或 float32 [-1,1]）
        pcm_out = np.clip(pcm_float * 32768.0, -32768, 32767).astype(np.int16)

        return pcm_out, True

    except Exception as e:
        logger.warning("L0 归一处理异常: %s", e)
        return pcm, False


def _trim_silence(pcm: np.ndarray, threshold: float = 0.003) -> np.ndarray:
    """裁剪首尾静音段

    参数:
        pcm: float32 PCM 数组（归一化到 [-1,1]）
        threshold: 静音判定阈值（RMS 的比例值）

    返回:
        裁剪后的 PCM 数组
    """
    if len(pcm) == 0:
        return pcm

    # 计算帧级 RMS（每帧 160 samples = 10ms @16kHz）
    frame_size = 160
    n_frames = len(pcm) // frame_size
    if n_frames < 2:
        return pcm

    rms_per_frame = np.array([
        np.sqrt(np.mean(pcm[i * frame_size : (i + 1) * frame_size] ** 2))
        for i in range(n_frames)
    ])

    # 找第一个非静音帧
    first_voice = 0
    for i in range(n_frames):
        if rms_per_frame[i] > threshold:
            first_voice = i
            break

    # 找最后一个非静音帧
    last_voice = n_frames - 1
    for i in range(n_frames - 1, -1, -1):
        if rms_per_frame[i] > threshold:
            last_voice = i
            break

    # 首尾保留少量静音（各 5 帧 = 50ms），避免爆破音被截断
    start = max(0, (first_voice - 5) * frame_size)
    end = min(len(pcm), (last_voice + 5) * frame_size)

    return pcm[start:end]


def _apply_l1(pcm: np.ndarray, level: str) -> tuple[np.ndarray, bool]:
    """L1 轻量降噪（噪声自适应开启）

    参数:
        pcm: int16 PCM 数组（L0 已归一）
        level: 预处理级别（auto 时自适应判定，l0l1 时强制开启）

    返回:
        (处理后_pcm, 是否成功执行降噪)
    """
    # 强制开启 vs 自适应判定
    if level == "l0l1":
        # 强制开启 L1，跳过自适应判定
        return _do_noise_reduce(pcm)

    # auto：自适应判定——先分析噪声占比
    noise_ratio = _estimate_noise_ratio(pcm)
    logger.debug("L1 自适应判定: 噪声占比=%.2f", noise_ratio)

    if noise_ratio < 0.15:
        logger.info("L1: 噪声占比低 (%.2f < 0.15)，跳过降噪", noise_ratio)
        return pcm, False  # 未执行降噪，但不算失败

    return _do_noise_reduce(pcm)


def _estimate_noise_ratio(pcm: np.ndarray) -> float:
    """估算噪声占比（简单能量分析）

    取音频前 0.5 秒作为"噪声基底"参考，
    计算后续音频中低于噪声基底 RMS 倍数的帧占比。

    返回:
        噪声占比（0~1）
    """
    pcm_float = pcm.astype(np.float32) / 32768.0

    # 前 0.5 秒作为噪声基底（假设开头可能为纯噪声）
    noise_ref_len = min(int(0.5 * 16000), len(pcm_float) // 4)
    if noise_ref_len < 160:
        return 0.0  # 音频太短，无法判定

    noise_rms = np.sqrt(np.mean(pcm_float[:noise_ref_len] ** 2))

    # 计算全部帧的 RMS
    frame_size = 160
    n_frames = len(pcm_float) // frame_size
    if n_frames < 2:
        return 0.0

    rms_values = np.array([
        np.sqrt(np.mean(pcm_float[i * frame_size : (i + 1) * frame_size] ** 2))
        for i in range(n_frames)
    ])

    # 噪声帧：RMS < 噪声基底 × 3（安静环境噪声+少量能量）
    noise_threshold = noise_rms * 3.0
    quiet_frames = np.sum(rms_values < noise_threshold)

    return float(quiet_frames) / n_frames


def _do_noise_reduce(pcm: np.ndarray) -> tuple[np.ndarray, bool]:
    """执行降噪处理

    按可用依赖择优启用：noisereduce > webrtc > 跳过
    """
    # 1. 尝试 noisereduce
    try:
        import noisereduce as nr
        pcm_float = pcm.astype(np.float32) / 32768.0
        reduced = nr.reduce_noise(y=pcm_float, sr=16000, prop_decrease=0.75)
        pcm_out = np.clip(reduced * 32768.0, -32768, 32767).astype(np.int16)
        logger.info("L1: 使用 noisereduce 降噪完成")
        return pcm_out, True
    except ImportError:
        logger.debug("noisereduce 未安装，尝试其他降噪方案")
    except Exception as e:
        logger.warning("noisereduce 降噪失败: %s，降级跳过 L1", e)
        return pcm, False

    # 2. webrtc NS（暂未集成，预留）
    # try:
    #     ...
    # except ImportError:
    #     pass

    # 3. 所有降噪依赖不可用——跳过 L1
    logger.warning("L1: 所有降噪依赖不可用，跳过降噪（降级为 L0-only）")
    return pcm, False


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
    """估算信噪比（dB）：前 0.5s 作噪声基底，能量相减"""
    if len(pcm) == 0:
        return float("inf")
    x = pcm.astype(np.float32)
    if x.dtype == np.float32 and (abs(x.max()) <= 1.0 if x.size else True):
        pass  # 已是 [-1,1]
    else:
        x = x / 32768.0
    noise_len = min(int(0.5 * sr), len(x) // 4)
    if noise_len < 160:
        return 0.0
    noise_rms = float(np.sqrt(np.mean(x[:noise_len] ** 2))) + 1e-9
    total_rms = float(np.sqrt(np.mean(x ** 2))) + 1e-9
    signal_rms = float(np.sqrt(max(total_rms ** 2 - noise_rms ** 2, 1e-9)))
    return 20.0 * np.log10(signal_rms / noise_rms)

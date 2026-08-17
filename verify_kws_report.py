"""KWS 调试报告验证脚本

对照实验设计：
  A) 报告声称的根因验证：归一化 vs 未归一化
  B) 报告声称的次因验证：get_result 解析 + reset 兼容性 + 尾部 flush
  C) ASR 对照：证明模型本身可以正确解码关键词的 token 序列
"""

import json
import wave
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models" / "kws-zipformer-zh-en"
TEST_DIR = MODEL_DIR / "test_wavs"

# ── 辅助函数 ──────────────────────────────────────────────

def load_wav(path: Path, normalize: bool = True):
    """加载 wav，返回 (samples_float32, sample_rate)"""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
        data = np.frombuffer(frames, dtype=np.int16).astype(np.float32)
    if normalize:
        data = data / 32768.0
    return data, sr


def kw_result_to_str(result) -> str:
    """兼容新旧版 get_result 返回值"""
    if result is None:
        return ""
    if isinstance(result, str):
        return result.strip()
    # 新版 sherpa-onnx 返回 KeywordResult 对象
    kw = getattr(result, "keyword", None)
    if kw:
        return kw.strip()
    return str(result)


# ── 实验 A：归一化对照 ─────────────────────────────────────

def experiment_a_normalization():
    """实验 A：唯一变量是音频归一化，其他条件完全相同"""
    print("=" * 60)
    print("实验 A：归一化 vs 未归一化（其他条件完全相同）")
    print("=" * 60)

    import sherpa_onnx

    # 使用官方 Python 示例的调用方式：全量 + tail + input_finished
    # 手动读 wav（不依赖 load_wav 的 normalize 参数，更直观）
    for wav_name in ["zh_5.wav", "en_0.wav"]:
        wav_path = TEST_DIR / wav_name
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
            samples_int16 = np.frombuffer(raw, dtype=np.int16)

        # ── 未归一化 ──
        data_raw = samples_int16.astype(np.float32)        # 范围 ±32768
        # ── 归一化 ──
        data_norm = samples_int16.astype(np.float32) / 32768.0  # 范围 [-1, 1]

        for label, data in [("未归一化", data_raw), ("归一化", data_norm)]:
            spotter = sherpa_onnx.KeywordSpotter(
                tokens=str(MODEL_DIR / "tokens.txt"),
                encoder=str(MODEL_DIR / "encoder-epoch-13-avg-2-chunk-16-left-64.onnx"),
                decoder=str(MODEL_DIR / "decoder-epoch-13-avg-2-chunk-16-left-64.onnx"),
                joiner=str(MODEL_DIR / "joiner-epoch-13-avg-2-chunk-16-left-64.onnx"),
                num_threads=1,
                max_active_paths=4,
                keywords_file=str(TEST_DIR / "keywords.txt"),
                keywords_score=1.0,
                keywords_threshold=0.25,
                num_trailing_blanks=1,
                provider="cpu",
            )
            tail = np.zeros(int(0.66 * sr), dtype=np.float32)
            stream = spotter.create_stream()
            stream.accept_waveform(sr, data)
            stream.accept_waveform(sr, tail)
            stream.input_finished()
            while spotter.is_ready(stream):
                spotter.decode_stream(stream)

            result = kw_result_to_str(spotter.get_result(stream))
            status = f"🎯 {result}" if result else "❌ 未命中"
            print(f"  {wav_name} | {label:8s} → {status}")

    print()


# ── 实验 B：极端参数扫描 ───────────────────────────────────

def experiment_b_extreme_params():
    """实验 B：归一化 + 极端参数（极高奖励、极低阈值），排除参数调优问题"""
    print("=" * 60)
    print("实验 B：归一化 + 极端参数扫描（排除参数问题）")
    print("=" * 60)

    import sherpa_onnx

    wav_path = TEST_DIR / "zh_5.wav"
    data, sr = load_wav(wav_path, normalize=True)

    for score in [1.0, 10.0, 100.0]:
        for threshold in [0.25, 0.01, 0.001]:
            spotter = sherpa_onnx.KeywordSpotter(
                tokens=str(MODEL_DIR / "tokens.txt"),
                encoder=str(MODEL_DIR / "encoder-epoch-13-avg-2-chunk-16-left-64.onnx"),
                decoder=str(MODEL_DIR / "decoder-epoch-13-avg-2-chunk-16-left-64.onnx"),
                joiner=str(MODEL_DIR / "joiner-epoch-13-avg-2-chunk-16-left-64.onnx"),
                num_threads=1,
                max_active_paths=20,
                keywords_file=str(TEST_DIR / "keywords.txt"),
                keywords_score=score,
                keywords_threshold=threshold,
                num_trailing_blanks=10,
                provider="cpu",
            )
            tail = np.zeros(int(0.66 * sr), dtype=np.float32)
            stream = spotter.create_stream()
            stream.accept_waveform(sr, data)
            stream.accept_waveform(sr, tail)
            stream.input_finished()
            while spotter.is_ready(stream):
                spotter.decode_stream(stream)

            result = kw_result_to_str(spotter.get_result(stream))
            if result:
                print(f"  🎯 score={score}, threshold={threshold}: {result}")
    print("  （若无 🎯 输出，说明所有极端参数均未命中 → 不是参数问题）")
    print()


# ── 实验 C：ASR 对照 ───────────────────────────────────────

def experiment_c_asr_control():
    """实验 C：用 OnlineRecognizer 验证模型能否正确识别关键词 token 序列"""
    print("=" * 60)
    print("实验 C：ASR 对照（验证模型本身是否正常）")
    print("=" * 60)

    from sherpa_onnx.lib._sherpa_onnx import (
        OnlineRecognizer as _OnlineRecognizer,
        OnlineRecognizerConfig,
        OnlineModelConfig,
        OnlineTransducerModelConfig,
        FeatureExtractorConfig,
    )

    transducer = OnlineTransducerModelConfig(
        encoder=str(MODEL_DIR / "encoder-epoch-13-avg-2-chunk-16-left-64.onnx"),
        decoder=str(MODEL_DIR / "decoder-epoch-13-avg-2-chunk-16-left-64.onnx"),
        joiner=str(MODEL_DIR / "joiner-epoch-13-avg-2-chunk-16-left-64.onnx"),
    )
    model_cfg = OnlineModelConfig(
        transducer=transducer,
        tokens=str(MODEL_DIR / "tokens.txt"),
        num_threads=1,
    )
    feat_cfg = FeatureExtractorConfig(sampling_rate=16000, feature_dim=80)
    rec_cfg = OnlineRecognizerConfig(
        feat_config=feat_cfg,
        model_config=model_cfg,
        decoding_method="greedy_search",
        enable_endpoint=False,
    )
    rec = _OnlineRecognizer(rec_cfg)

    for wav_name in ["zh_5.wav", "en_0.wav"]:
        data, sr = load_wav(TEST_DIR / wav_name, normalize=True)
        tail = np.zeros(int(0.66 * sr), dtype=np.float32)
        s = rec.create_stream()
        s.accept_waveform(sr, data)
        s.accept_waveform(sr, tail)
        s.input_finished()
        while rec.is_ready(s):
            rec.decode_stream(s)
        text = rec.get_result(s).text
        print(f"  {wav_name} ASR 输出: {text}")

    print()
    print("  若 zh_5.wav 输出包含 'zhōuwàngjūn'（周望军），")
    print("  说明模型本身能正确解码关键词 token 序列。")
    print("  若同时 KWS 模式（实验 A/B）未命中 → 确认为 sherpa-onnx KeywordSpotter bug。")
    print()


# ── 实验 D：get_result 解析兼容性 ──────────────────────────

def experiment_d_result_parsing():
    """实验 D：验证 get_result 返回值类型及解析方式"""
    print("=" * 60)
    print("实验 D：get_result 返回值类型验证")
    print("=" * 60)

    import sherpa_onnx

    # 用 en_0.wav + 归一化，至少让模型推理一次
    data, sr = load_wav(TEST_DIR / "en_0.wav", normalize=True)

    spotter = sherpa_onnx.KeywordSpotter(
        tokens=str(MODEL_DIR / "tokens.txt"),
        encoder=str(MODEL_DIR / "encoder-epoch-13-avg-2-chunk-16-left-64.onnx"),
        decoder=str(MODEL_DIR / "decoder-epoch-13-avg-2-chunk-16-left-64.onnx"),
        joiner=str(MODEL_DIR / "joiner-epoch-13-avg-2-chunk-16-left-64.onnx"),
        num_threads=1,
        max_active_paths=4,
        keywords_file=str(TEST_DIR / "keywords.txt"),
        provider="cpu",
    )
    tail = np.zeros(int(0.66 * sr), dtype=np.float32)
    stream = spotter.create_stream()
    stream.accept_waveform(sr, data)
    stream.accept_waveform(sr, tail)
    stream.input_finished()
    while spotter.is_ready(stream):
        spotter.decode_stream(stream)

    raw = spotter.get_result(stream)
    print(f"  get_result 类型: {type(raw).__name__}")
    print(f"  repr: {raw!r}")

    # 检查是否是 KeywordResult 对象
    if hasattr(raw, "keyword"):
        print(f"  → 是 KeywordResult 对象，有 .keyword / .tokens / .timestamps 属性")
        print(f"  → 用 json.loads() 会抛异常！应直接用 .keyword 属性")
    elif isinstance(raw, str):
        print(f"  → 是字符串，json.loads() 会失败（非 JSON 格式）")
    print()


# ── main ───────────────────────────────────────────────────

def main():
    print()
    print("╔══════════════════════════════════════════════════════╗")
    print("║     KWS 调试报告验证 —— 对照实验                      ║")
    print("╚══════════════════════════════════════════════════════╝")
    print()

    experiment_a_normalization()
    experiment_b_extreme_params()
    experiment_c_asr_control()
    experiment_d_result_parsing()

    print("=" * 60)
    print("判断标准：")
    print("  若实验 A 中「归一化」仍然 ❌ → 报告根因判断错误")
    print("  若实验 B 所有极端参数都 ❌ → 排除参数调优假说")
    print("  若实验 C 能输出 'zhōuwàngjūn'  → 模型本身正常")
    print("  若 A+B+C 都指向同一结论 → sherpa-onnx KeywordSpotter bug")
    print("=" * 60)


if __name__ == "__main__":
    main()

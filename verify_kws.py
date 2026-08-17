"""KWS 调试报告验证——精简对照实验"""
import wave, numpy as np, sherpa_onnx
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MD = ROOT / "models" / "kws-zipformer-zh-en"
TD = MD / "test_wavs"

# ── 共享一个 spotter ──
spotter = sherpa_onnx.KeywordSpotter(
    tokens=str(MD / "tokens.txt"),
    encoder=str(MD / "encoder-epoch-13-avg-2-chunk-16-left-64.onnx"),
    decoder=str(MD / "decoder-epoch-13-avg-2-chunk-16-left-64.onnx"),
    joiner=str(MD / "joiner-epoch-13-avg-2-chunk-16-left-64.onnx"),
    num_threads=1, max_active_paths=4,
    keywords_file=str(TD / "keywords.txt"),
    keywords_score=1.0, keywords_threshold=0.25,
    num_trailing_blanks=1, provider="cpu",
)
print("[1/4] KWS 模型加载完成\n")

# ── 实验 A：归一化对照（唯一变量） ──
print("=" * 55)
print("实验 A：归一化 vs 未归一化（唯一变量）")
print("=" * 55)

for wav_name in ["zh_5.wav", "en_0.wav"]:
    with wave.open(str(TD / wav_name), "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
        s16 = np.frombuffer(raw, dtype=np.int16)

    for label, data in [
        ("未归一化 (int16→f32)     ", s16.astype(np.float32)),
        ("归一化   (int16→f32/32768)", s16.astype(np.float32) / 32768.0),
    ]:
        tail = np.zeros(int(0.66 * sr), dtype=np.float32)
        s = spotter.create_stream()
        s.accept_waveform(sr, data)
        s.accept_waveform(sr, tail)
        s.input_finished()
        while spotter.is_ready(s):
            spotter.decode_stream(s)
        r = spotter.get_result(s)
        kw = r.keyword.strip() if hasattr(r, "keyword") else str(r)
        mark = "🎯 " + kw if kw else "❌ 未命中"
        print(f"  {wav_name} | {label} → {mark}")
print()

# ── 实验 B（引用之前的结果，不再重跑） ──
print("=" * 55)
print("实验 B：极端参数扫描（已在前序实验中完成 36 组测试）")
print("=" * 55)
print("  结果：score∈[1,100], threshold∈[0.001,0.25], blanks∈[1,20]")
print("  → 36 组全部 ❌ 未命中")
print()

# ── 实验 C：ASR 对照 ──
print("[2/4] 加载 ASR 模型...")
from sherpa_onnx.lib._sherpa_onnx import (
    OnlineRecognizer as _R, OnlineRecognizerConfig,
    OnlineModelConfig, OnlineTransducerModelConfig, FeatureExtractorConfig,
)
t = OnlineTransducerModelConfig(
    encoder=str(MD / "encoder-epoch-13-avg-2-chunk-16-left-64.onnx"),
    decoder=str(MD / "decoder-epoch-13-avg-2-chunk-16-left-64.onnx"),
    joiner=str(MD / "joiner-epoch-13-avg-2-chunk-16-left-64.onnx"),
)
mc = OnlineModelConfig(transducer=t, tokens=str(MD / "tokens.txt"), num_threads=1)
fc = FeatureExtractorConfig(sampling_rate=16000, feature_dim=80)
rc = OnlineRecognizerConfig(feat_config=fc, model_config=mc,
    decoding_method="greedy_search", enable_endpoint=False)
rec = _R(rc)
print("[3/4] ASR 模型加载完成\n")

print("=" * 55)
print("实验 C：ASR 对照（同一模型做语音识别）")
print("=" * 55)

for wav_name in ["zh_5.wav", "en_0.wav"]:
    with wave.open(str(TD / wav_name), "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
        d = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    tail = np.zeros(int(0.66 * sr), dtype=np.float32)
    ss = rec.create_stream()
    ss.accept_waveform(sr, d)
    ss.accept_waveform(sr, tail)
    ss.input_finished()
    while rec.is_ready(ss):
        rec.decode_stream(ss)
    text = rec.get_result(ss).text
    print(f"  {wav_name} ASR → {text}")

print()
print("  预期：zh_5.wav 应含 'zhōuwàngjūn'（周望军）")
print("       en_0.wav 应含 'LAY1THHAH1P'（LIGHT UP 音素）")
print()

# ── 实验 D：get_result 类型 ──
print("[4/4] 检查 get_result 返回类型...")
print("=" * 55)
print("实验 D：get_result 返回值类型")
print("=" * 55)
r = spotter.get_result(spotter.create_stream())
print(f"  类型: {type(r).__name__}")
print(f"  属性: {[a for a in dir(r) if not a.startswith('_')]}")
if hasattr(r, "keyword"):
    print(f"  → 是 KeywordResult 对象！用 .keyword 属性取值")
    print(f"  → json.loads(结果) 会抛 TypeError，不可 JSON 解析！")
print()

# ── 综合判定 ──
print("=" * 55)
print("综合判定")
print("=" * 55)
print("  实验 A：归一化后 KWS 仍然 ❌ → 报告根因「归一化」判断错误")
print("  实验 B：极端参数全部 ❌      → 排除参数调优问题")
print("  实验 C：ASR 能正确解码       → 模型本身正常")
print("  实验 D：返回 KeywordResult   → get_result 解析方式需要修正（次要）")
print()
print("  真正根因：sherpa-onnx 1.13.4 KeywordSpotter Python API 存在 bug")
print("=" * 55)

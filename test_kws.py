"""KWS 唤醒词检测独立测试

用模型的测试音频验证 KWS 功能是否正常。
注意：sherpa-onnx 的 KeywordSpotter.get_result() 返回的是显示名字符串
（如 "周望军"），且必须在 decode_stream 循环内部反复调用、命中即 reset_stream；
循环结束后才调一次会拿到空结果 -> 0 命中。
"""

import wave
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def parse_keyword(result) -> str:
    """兼容 get_result 不同版本的返回类型。"""
    if not result:
        return ""
    if hasattr(result, "keyword"):          # 旧版 KeywordResult 对象
        return result.keyword
    if isinstance(result, str) and result.startswith("{"):
        try:
            import json
            return json.loads(result).get("keyword", "")
        except Exception:
            return result
    return str(result)


def main():
    model_dir = ROOT / "models" / "kws-zipformer-zh-en"
    test_wav_dir = model_dir / "test_wavs"

    # 使用测试用的 keywords.txt（自带"周望军"等测试唤醒词）
    test_keywords = test_wav_dir / "keywords.txt"
    print(f"测试关键词文件: {test_keywords}")
    print(f"测试关键词内容:\n{test_keywords.read_text(encoding='utf-8')}")

    import sherpa_onnx

    # 优先使用 fp32 模型（Windows 下 int8 量化版可能降低精度，与 detector.py 一致）
    enc_fp32 = model_dir / "encoder-epoch-13-avg-2-chunk-16-left-64.onnx"
    enc_int8 = model_dir / "encoder-epoch-13-avg-2-chunk-16-left-64.int8.onnx"
    jo_fp32 = model_dir / "joiner-epoch-13-avg-2-chunk-16-left-64.onnx"
    jo_int8 = model_dir / "joiner-epoch-13-avg-2-chunk-16-left-64.int8.onnx"
    encoder = str(enc_fp32 if enc_fp32.exists() else enc_int8)
    joiner = str(jo_fp32 if jo_fp32.exists() else jo_int8)

    spotter = sherpa_onnx.KeywordSpotter(
        tokens=str(model_dir / "tokens.txt"),
        encoder=encoder,
        decoder=str(model_dir / "decoder-epoch-13-avg-2-chunk-16-left-64.onnx"),
        joiner=joiner,
        num_threads=1,
        max_active_paths=4,
        keywords_file=str(test_keywords),
        keywords_score=1.0,
        keywords_threshold=0.25,
        num_trailing_blanks=1,
        provider="cpu",
    )
    print("✅ KWS 模型加载成功\n")

    # 遍历所有测试音频，只要有任意一次命中即视为 KWS 功能正常
    wav_files = sorted(test_wav_dir.glob("*.wav"))
    if not wav_files:
        print("❌ 未找到测试音频")
        return

    total_hits = 0
    for test_wav in wav_files:
        with wave.open(str(test_wav), "rb") as wf:
            sr = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
        # 归一化到 [-1, 1]（sherpa-onnx fbank 要求此范围）
        data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0

        stream = spotter.create_stream()
        frame_size = int(0.08 * sr)  # 80ms
        hits = 0
        for i in range(0, len(data), frame_size):
            frame = data[i:i + frame_size]
            if len(frame) < frame_size:
                frame = np.pad(frame, (0, frame_size - len(frame)))
            stream.accept_waveform(sr, frame)
            while spotter.is_ready(stream):
                spotter.decode_stream(stream)
                # 必须在 decode_stream 循环内反复取结果
                kw = parse_keyword(spotter.get_result(stream))
                if kw:
                    print(f"  🎯 命中! {test_wav.name} 帧#{i // frame_size}: keyword={kw}")
                    hits += 1
                    spotter.reset_stream(stream)

        # 尾部补静音 + 标记结束，确保结尾附近的唤醒词被 flush
        stream.accept_waveform(sr, np.zeros(int(0.66 * sr), dtype=np.float32))
        stream.input_finished()
        while spotter.is_ready(stream):
            spotter.decode_stream(stream)
            kw = parse_keyword(spotter.get_result(stream))
            if kw:
                print(f"  🎯 命中! {test_wav.name} (结尾flush): keyword={kw}")
                hits += 1
                spotter.reset_stream(stream)

        total_hits += hits
        print(f"  {test_wav.name}: 命中 {hits} 次")

    print()
    if total_hits > 0:
        print(f"✅ KWS 测试通过！共命中 {total_hits} 次")
    else:
        print("❌ KWS 未命中任何唤醒词！")
        print()
        print("排查建议：")
        print("  1. 确认 keywords.txt 的 token 存在于 tokens.txt")
        print("  2. 确认 get_result 在 decode_stream 循环内部调用")
        print("  3. 用官方 CLI 交叉验证: sherpa-onnx-keyword-spotter ...")
        sys.exit(1)


if __name__ == "__main__":
    main()

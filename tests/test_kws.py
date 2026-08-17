"""KWS 唤醒词检测测试（TC-2.1.1, TC-2.1.2）。

对应：REQ-2.1 / AC-2.1.1
依赖：models/kws-zipformer-zh-en/test_wavs/ 下的模型与测试音频。
"""
import wave
from pathlib import Path

import numpy as np
import pytest

from wakeword.detector import WakeWordDetector, chinese_to_keyword_format


def _load_test_spotter(test_wavs: Path) -> "WakeWordDetector":
    """用测试用 keywords.txt 构造一个 WakeWordDetector（不依赖线上 keywords.txt）。"""
    # 复用 detector 的构造逻辑：把测试 keywords.txt 当作 keywords_file 传入
    model_dir = test_wavs.parent
    return WakeWordDetector(
        model_dir=str(model_dir),
        keywords_file=str(test_wavs / "keywords.txt"),
        cooldown_seconds=0.0,  # 测试时关闭冷却，便于重复命中
    )


def _require_sherpa():
    """sherpa_onnx 不可用时跳过相关用例。"""
    try:
        import sherpa_onnx  # noqa: F401
    except ImportError:
        pytest.skip("sherpa_onnx 未安装，跳过需真实模型的 KWS 用例")


def _read_wav_frames(wav_path: Path, frame_size: int):
    """读取 wav 为 80ms int16 帧列表，尾部不足一帧则 pad。"""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    data = np.frombuffer(raw, dtype=np.int16)
    frames = []
    for i in range(0, len(data), frame_size):
        fr = data[i:i + frame_size]
        if len(fr) < frame_size:
            fr = np.pad(fr, (0, frame_size - len(fr)))
        frames.append(fr)
    return sr, frames


@pytest.mark.implemented
def test_kws_detect(kws_test_wavs):
    """TC-2.1.1：给定含唤醒词测试音频，process 至少命中一次。"""
    if kws_test_wavs is None:
        pytest.skip("KWS 测试模型/音频不存在 (models/kws-zipformer-zh-en/test_wavs)")

    _require_sherpa()
    detector = _load_test_spotter(kws_test_wavs)
    wav_files = sorted(kws_test_wavs.glob("*.wav"))
    assert wav_files, "未找到测试音频"

    total_hits = 0
    frame_size = int(0.08 * 16000)
    for wav in wav_files:
        sr, frames = _read_wav_frames(wav, frame_size)
        for fr in frames:
            # detector.process 期望 int16 帧
            result = detector.process(fr.astype(np.int16))
            if result is not None:
                wake_word, confidence = result
                assert isinstance(wake_word, str) and wake_word
                # sherpa-onnx KWS 不输出置信度，第二项必须为 None
                assert confidence is None
                total_hits += 1
                detector.reset_cooldown()
        detector.reset()

    assert total_hits > 0, "KWS 未命中任何唤醒词"


@pytest.mark.implemented
def test_keyword_add_remove(repo_root):
    """TC-2.1.2：运行时增删唤醒词，幂等且 keywords.txt 状态一致。"""
    model_dir = repo_root / "models" / "kws-zipformer-zh-en"
    if not model_dir.exists():
        pytest.skip("KWS 模型不存在，无法构造检测器")
    _require_sherpa()

    keywords_file = repo_root / "models" / "kw_test_tmp.txt"
    # 准备一个临时 keywords.txt（复制线上内容，避免污染）
    src = repo_root / "models" / "keywords.txt"
    base_lines = src.read_text(encoding="utf-8").splitlines() if src.exists() else []
    keywords_file.write_text("\n".join(base_lines) + "\n", encoding="utf-8", newline="\n")

    try:
        detector = WakeWordDetector(
            model_dir=str(model_dir),
            keywords_file=str(keywords_file),
            cooldown_seconds=0.0,
        )
        new_word = "测试新词"

        # 拼音转换应能产出非空行
        kw_line = chinese_to_keyword_format(new_word)
        assert kw_line and "@" in kw_line, "中文转拼音格式失败"

        added1 = detector.add_keyword_chinese(new_word)
        assert added1 is True, "首次添加应返回 True"
        added2 = detector.add_keyword_chinese(new_word)
        assert added2 is False, "重复添加应幂等返回 False"

        content = keywords_file.read_text(encoding="utf-8")
        assert new_word in content, "keywords.txt 应含新词显示名"

        removed = detector.remove_keyword_chinese(new_word)
        assert removed is True, "移除应返回 True"
        content2 = keywords_file.read_text(encoding="utf-8")
        assert new_word not in content2, "移除后 keywords.txt 不应含该词"
    finally:
        if keywords_file.exists():
            keywords_file.unlink()

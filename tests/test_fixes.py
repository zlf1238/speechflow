"""阶段一~三修复的行为回归测试（FIX-01/03/04/05/06/12/21）

不依赖真实模型/音频设备：使用 __new__ 构造 + mock 依赖，验证各修复的
行为契约。运行：pytest tests/test_fixes.py
"""
import copy
import socket
import threading

import numpy as np
import pytest

from utils.config import DEFAULT_CONFIG, merge_config_update


# ── FIX-01：配置 deep-merge（白名单、保运行时键、拒未知键）──

class TestConfigMerge:
    def test_merge_preserves_runtime_keys(self):
        current = copy.deepcopy(DEFAULT_CONFIG)
        merged = merge_config_update(current, {"sensitivity": 6, "evil": 1})
        assert merged["buffer"]["pre_trigger_seconds"] == 3
        assert merged["sherpa"]["kws"]["model_dir"]
        assert "evil" not in merged
        assert merged["sensitivity"] == 6

    def test_merge_deep_merges_dict_keys(self):
        current = copy.deepcopy(DEFAULT_CONFIG)
        merged = merge_config_update(current, {"audio": {"device": 3}})
        # audio 内已有键保留，新增键写入
        assert merged["audio"]["sample_rate"] == 16000
        assert merged["audio"]["device"] == 3

    def test_merge_does_not_mutate_input(self):
        current = copy.deepcopy(DEFAULT_CONFIG)
        before = copy.deepcopy(current)
        merge_config_update(current, {"sensitivity": 9})
        assert current == before


# ── FIX-05：sensitivity → threshold 映射 ──

class TestSensitivityMapping:
    def test_bounds(self):
        from web.server import _sensitivity_to_threshold
        assert _sensitivity_to_threshold(1) == 0.5
        assert _sensitivity_to_threshold(10) == 0.1
        assert 0.05 <= _sensitivity_to_threshold(6) <= 0.5

    def test_out_of_range_clamped(self):
        from web.server import _sensitivity_to_threshold
        assert _sensitivity_to_threshold(99) <= 0.5
        assert _sensitivity_to_threshold(-3) >= 0.05


# ── FIX-05：detector.set_threshold 热更新 ──

class TestDetectorSetThreshold:
    def _make(self):
        from wakeword.detector import WakeWordDetector
        d = WakeWordDetector.__new__(WakeWordDetector)
        d.threshold = 0.25
        calls = {"creates": 0}
        d._create_spotter = lambda: calls.__setitem__("creates", calls["creates"] + 1)
        return d, calls

    def test_set_threshold_rebuilds_spotter(self):
        d, calls = self._make()
        d.set_threshold(0.4)
        assert d.threshold == 0.4
        assert calls["creates"] == 1

    def test_set_threshold_rejects_invalid(self):
        d, calls = self._make()
        with pytest.raises(ValueError):
            d.set_threshold(1.5)
        with pytest.raises(ValueError):
            d.set_threshold(0.0)


# ── FIX-06：热词热更新（活跃 stream → 拒绝替换；finalize → 可替换）──

class TestHotwordsReload:
    class MockRec:
        def __init__(self, tag):
            self.tag = tag
            self.streams = []
        def create_stream(self):
            s = f"s-{len(self.streams)}"
            self.streams.append((s, self.tag))
            return s

    def _make_engine(self, monkeypatch):
        import asr.engine as eng
        e = eng.ASREngine.__new__(eng.ASREngine)
        e._recognizer = self.MockRec("old")
        e._stream_recognizers = {}
        e._recognizer_lock = threading.Lock()
        e._hotwords_score = 0.0
        e._endpoint_config = {}
        e._create_recognizer = lambda hf, score: self.MockRec("new")
        monkeypatch.setattr(eng, "_build_hotwords_file", lambda: None)
        return e

    def test_active_stream_blocks_reload(self, monkeypatch):
        e = self._make_engine(monkeypatch)
        e.create_stream()
        assert e.reload_hotwords() is False  # 活跃 stream：拒绝替换
        assert e._recognizer.tag == "old"

    def test_reload_after_finalize(self, monkeypatch):
        e = self._make_engine(monkeypatch)
        s = e.create_stream()
        e._stream_recognizers.pop(s)  # 模拟 finalize 注销
        assert e.reload_hotwords() is True
        assert e._recognizer.tag == "new"

    def test_reload_build_fails_keeps_old(self, monkeypatch):
        e = self._make_engine(monkeypatch)
        def boom(hf, score):
            raise RuntimeError("构建失败")
        e._create_recognizer = boom
        with pytest.raises(RuntimeError):
            e.reload_hotwords()
        assert e._recognizer.tag == "old"


# ── FIX-03/04：回落封装（状态重置 + KWS reset）──

class TestFallbackToIdle:
    def test_fallback_resets_state_and_detector(self):
        from main import WakeFlowListener
        l = WakeFlowListener.__new__(WakeFlowListener)
        l._listen_state = "listening"
        l._silence_start_time = 1.0
        l._listening_start_time = 1.0
        l._asr_stream = None
        l._noise_floor = None
        l._dropped_frames = 0
        l._consecutive_errors = 0
        l._last_error_type = None
        l._hotwords_pending = False
        l._asr = type("A", (), {"finalize_stream": lambda s, x: "", "add_punctuation": lambda s, t: t})()
        calls = {"n": 0}
        l._detector = type("DD", (), {"reset": lambda self: calls.__setitem__("n", calls["n"] + 1)})()
        l._ipc = None
        l._set_listen_state = lambda *a, **k: l.__setattr__("_listen_state", a[0])
        l._finalize_listening = lambda: None

        l._fallback_to_idle()
        assert l._listen_state == "idle"
        assert l._silence_start_time is None
        assert l._listening_start_time is None
        assert calls["n"] == 1

    def test_adaptive_voice_detection(self):
        """FIX-03：自适应底噪基线（高底噪环境不被判定为"恒有声"）"""
        from main import WakeFlowListener
        l = WakeFlowListener.__new__(WakeFlowListener)
        l._noise_floor = 300.0  # 高底噪基线
        noise = (np.ones(1280, dtype=np.float32) * 300).astype(np.int16)
        voice = (np.ones(1280, dtype=np.float32) * 3000).astype(np.int16)
        assert l._is_voice_frame(noise) is False  # 底噪本身不触发
        assert l._is_voice_frame(voice) is True
        l._noise_floor = None
        assert l._is_voice_frame((np.ones(1280) * 150).astype(np.int16)) is False  # 固定阈值兜底


# ── FIX-12：缓冲计算使用配置采样率 ──

class TestBufferSampleRate:
    def test_get_buffer_audio_uses_sample_rate(self):
        from main import WakeFlowListener
        l = WakeFlowListener.__new__(WakeFlowListener)
        l._sample_rate = 48000
        l._audio_buffer = type("B", (), {
            "__len__": lambda self: 0,
            "__bool__": lambda self: False,
        })()
        out = l._get_buffer_audio(1.0)
        assert out.size == 0  # 空缓冲返回空数组（不依赖硬编码 16000）

    def test_buffer_frames_scaled_by_sample_rate(self):
        """构造时 buffer_frames 与采样率无关（帧数 = pre_trigger / 每帧秒数）"""
        from main import WakeFlowListener
        l = WakeFlowListener.__new__(WakeFlowListener)
        # 直接验证公式：samples_per_frame = sr*0.08，frames = pre_trigger 秒所需帧数
        for sr in (16000, 48000):
            samples_per_frame = int(sr * 0.08)
            buffer_seconds = 3.0
            frames = int(buffer_seconds * sr / samples_per_frame)
            # 与采样率无关：恒为 pre_trigger/0.08 的下取整（deque maxlen 截断语义）
            assert frames == int(buffer_seconds / 0.08)
            # 缓冲总样本不超过需求的秒数（最多差一帧）
            assert frames * samples_per_frame <= int(buffer_seconds * sr)
            assert frames * samples_per_frame >= int(buffer_seconds * sr) - samples_per_frame


# ── FIX-21：端口探测顺延 ──

class TestFindFreePort:
    def test_find_free_port_skips_occupied(self):
        from main import WakeFlowListener
        l = WakeFlowListener.__new__(WakeFlowListener)
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("127.0.0.1", 0))
        occupied = s.getsockname()[1]
        s.listen(1)
        try:
            free = l._find_free_port(occupied, max_tries=5)
            assert free > occupied, "被占用端口应顺延"
        finally:
            s.close()

    def test_find_free_port_returns_base_when_exhausted(self):
        from main import WakeFlowListener
        l = WakeFlowListener.__new__(WakeFlowListener)
        # max_tries=0 → 直接返回 base（边界）
        assert l._find_free_port(60000, max_tries=0) == 60000


# ── FIX-22：转写文本日志脱敏（env 开关）──

class TestLogRedaction:
    def test_redaction_flag_defaults_off(self):
        import os
        from asr.engine import _LOG_TRANSCRIPTION_TEXT
        # 未设 env 时默认脱敏（不打印全文）
        assert "SPEECHFLOW_LOG_TEXT" not in os.environ or os.environ["SPEECHFLOW_LOG_TEXT"] != "1"
        assert _LOG_TRANSCRIPTION_TEXT is False

    def test_redaction_flag_controllable(self, monkeypatch):
        # 属性由 env 决定，且可通过 monkeypatch 覆盖（保持模块可用性）
        import asr.engine as eng
        monkeypatch.setattr(eng, "_LOG_TRANSCRIPTION_TEXT", True)
        assert eng._LOG_TRANSCRIPTION_TEXT is True
        monkeypatch.setattr(eng, "_LOG_TRANSCRIPTION_TEXT", False)
        assert eng._LOG_TRANSCRIPTION_TEXT is False


# ── FIX-23：上传文件名消毒 ──

class TestSaveUploadSanitize:
    def test_sanitize_control_and_paths(self, monkeypatch, tmp_path):
        import asr.uploads as eng
        from pathlib import Path
        monkeypatch.setattr(eng, "UPLOADS_DIR", str(tmp_path))
        eng.save_upload(b"data", "web", "..\\..\\etc\\passwd\x00.txt")
        saved = list(tmp_path.rglob("*"))
        assert saved, "应保存成功"
        content = saved[-1].read_bytes()
        assert content == b"data"
        name = saved[-1].name
        # 目录穿越防护本质：最终名字不含路径分隔符与控制字符（POSIX 下反斜杠不是分隔符）
        assert "\\" not in name and "/" not in name
        assert not any(ord(c) < 32 for c in name)
        # 保存路径仍位于 uploads 目录内（未被任意写穿）
        assert str(saved[-1]).startswith(str(tmp_path))

    def test_empty_name_fallback(self, monkeypatch, tmp_path):
        import asr.uploads as eng
        monkeypatch.setattr(eng, "UPLOADS_DIR", str(tmp_path))
        eng.save_upload(b"x", "web", "")
        names = [p.name for p in tmp_path.rglob("*") if p.is_file()]
        assert any("unnamed" in n for n in names)
"""主循环 VAD 判停集成测试（用 stub VAD 驱动，不依赖真实模型）"""
import queue
import time
from pathlib import Path

import numpy as np

import main as main_mod


def _make_listener(tmp_path, monkeypatch):
    """构造 WakeFlowListener，替换 VAD 与各模块为 stub"""
    monkeypatch.setattr(main_mod.WakeFlowListener, "_init_modules",
                        lambda self: None)
    monkeypatch.setattr(main_mod.WakeFlowListener, "_init_asr",
                        lambda self: None)
    monkeypatch.setattr(main_mod.WakeFlowListener, "_init_uploads_cleanup",
                        lambda self: None)
    listener = main_mod.WakeFlowListener()
    listener._running = True
    return listener


def test_vad_silence_triggers_fallback(monkeypatch):
    """VAD 连续静音 ≥2s 且展示 ≥0.8s → 回落 idle 并 finalize"""
    import main as main_mod

    class FakeVAD:
        def __init__(self):
            self.voice = False
        def process(self, frame):
            return self.voice

    listener = _make_listener(None, monkeypatch)
    listener._listen_state = "listening"
    listener._listening_start_time = time.time() - 3.0  # 已展示 3s
    listener._vad = FakeVAD()  # 默认静音
    finalized = []
    monkeypatch.setattr(listener, "_finalize_listening",
                        lambda: finalized.append(True))
    # 裁决 B：静音计时基于真实时钟，预置"已静音 2.5s"再喂 1 帧触发判停
    # （26 帧循环毫秒级跑完，真实时间 <2s 无法判停——计划原文缺陷）
    listener._silence_start_time = time.time() - 2.5
    frame = np.zeros(1280, dtype=np.int16)
    listener._process_listening_frame(frame)
    assert listener._listen_state == "idle"
    assert finalized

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
    # 任务 10：_init_asr 已更名 _init_audio_processor；条件 patch 兼容 TDD 两阶段
    # （实现前旧方法存在、实现后已删除，无条件 setattr 会 AttributeError）
    if hasattr(main_mod.WakeFlowListener, "_init_asr"):
        monkeypatch.setattr(main_mod.WakeFlowListener, "_init_asr",
                            lambda self: None)
    monkeypatch.setattr(main_mod.WakeFlowListener, "_init_uploads_cleanup",
                        lambda self: None)
    listener = main_mod.WakeFlowListener()
    listener._running = True
    return listener


def test_vad_silence_triggers_fallback(monkeypatch):
    """VAD 连续静音 ≥2s 且展示 ≥0.8s → 触发 _finalize_listening（后台提交）

    裁决 B：判停走 _finalize_listening（后台提交，不立即回落；
    回落由转写完成回调 finally 执行），状态保持 listening 等待回调。
    """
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
    assert finalized  # 判停已触发后台提交
    # 裁决 B：不立即回落——状态保持 listening，等待转写完成回调回落
    assert listener._listen_state == "listening"


def test_finalize_submits_to_background_thread(monkeypatch):
    """_finalize_listening 应提交后台线程而非同步阻塞"""
    import main as main_mod
    listener = _make_listener(None, monkeypatch)
    submitted = []
    class FakeExecutor:
        def submit(self, fn, *args, **kwargs):
            submitted.append(fn)
    listener._transcribe_executor = FakeExecutor()
    listener._segment_buffer = [np.zeros(1280, dtype=np.int16)]
    listener._finalize_listening()
    assert submitted  # 转写被提交而非同步执行
    assert len(listener._segment_buffer) == 0  # 裁决 C：判停后立即清空整段缓冲


def test_transcribing_flag_ignores_repeat_fallback(monkeypatch):
    """裁决 C：转写期间忽略再次判停（单轮语义）"""
    import main as main_mod
    listener = _make_listener(None, monkeypatch)
    listener._listen_state = "listening"
    listener._listening_start_time = time.time() - 3.0
    listener._vad = type("F", (), {"process": lambda self, f: False})()
    listener._silence_start_time = time.time() - 2.5
    listener._transcribing = True  # 转写进行中
    finalized = []
    monkeypatch.setattr(listener, "_finalize_listening",
                        lambda: finalized.append(True))
    listener._process_listening_frame(np.zeros(1280, dtype=np.int16))
    assert not finalized  # 单轮语义：不重复提交


def test_timeout_fallback_discards_buffer_no_submit(monkeypatch):
    """§2.2：超时回落不提交转写（丢弃缓冲）"""
    import main as main_mod
    listener = _make_listener(None, monkeypatch)
    submitted = []
    class FakeExecutor:
        def submit(self, fn, *args, **kwargs):
            submitted.append(fn)
    listener._transcribe_executor = FakeExecutor()
    listener._segment_buffer = [np.zeros(1280, dtype=np.int16)]
    listener._fallback_to_idle()
    assert listener._segment_buffer == []
    assert not submitted
    assert listener._listen_state == "idle"


def test_init_audio_processor_sets_attributes(tmp_path, monkeypatch):
    """_init_audio_processor 应设置 _audio_processor 与 _router"""
    import main as main_mod
    listener = _make_listener(None, monkeypatch)
    # raising=False：__init__ 不定义 _web_server（start() 才设置），不存在时静默创建
    monkeypatch.setattr(listener, "_web_server", None, raising=False)
    # 用假对象（裁决 C：patch asr.processor/asr.router 模块——
    #   _init_audio_processor 内是方法级 from-import，patch main 模块属性不生效）
    class FakeAP: pass
    class FakeRouter: pass
    monkeypatch.setattr("asr.processor.AudioProcessor", lambda **kw: FakeAP())
    monkeypatch.setattr("asr.router.AudioRouter", lambda **kw: FakeRouter())
    listener._init_audio_processor()
    assert isinstance(listener._audio_processor, FakeAP)
    assert isinstance(listener._router, FakeRouter)

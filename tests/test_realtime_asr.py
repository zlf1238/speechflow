"""实时语音转文字测试（TC-2.2.1 / TC-2.6.1，目标架构非流式版）。

对应：REQ-2.2 / REQ-2.6 / AC-2.2.1 / AC-2.6.1
验证（台账 #5 重写，任务 14 最终评审修复）：
- 唤醒 → listening 状态 + state_changed/wakeword_detected 广播；
- VAD 判停（静音 ≥ 静音回落阈值且展示 ≥ 0.8s）→ _finalize_listening 后台提交整段缓冲；
- _run_transcribe_task：AudioProcessor 转写 → 广播 final_text → 回落 idle + KWS 重置。

不依赖真实麦克风/模型：FakeVAD（process 返回 False=静音）+ stub `_audio_processor`
（transcribe 返回固定文本）+ 记录型/同步 executor，驱动 WakeFlowListener 逻辑。
"""
import queue
import time
from collections import deque

import numpy as np
import pytest

from main import WakeFlowListener


class FakeVAD:
    """FakeVAD：process(samples) 返回 self._speech（False=静音，True=人声）"""
    def __init__(self, speech: bool = False):
        self._speech = speech
        self.processed = 0

    def process(self, samples) -> bool:
        self.processed += 1
        return self._speech


class StubAudioProcessor:
    """stub AudioProcessor：transcribe 返回固定文本，不加载真实模型"""
    def __init__(self, text: str = "你好世界"):
        self.text = text
        self.calls = []

    def transcribe(self, pcm, sr, enhanced=False, normalize=True) -> dict:
        self.calls.append((len(pcm), sr, enhanced, normalize))
        return {
            "text": self.text,
            "duration": len(pcm) / sr if sr else 0.0,
            "segments": [],
            "preprocess_applied": "l0",
        }


class RecordingExecutor:
    """记录型 executor：submit 不执行，仅记录（用于断言"提交后台任务"）"""
    def __init__(self):
        self.submitted = []

    def submit(self, fn, *args, **kwargs):
        self.submitted.append((fn, args, kwargs))


class SyncExecutor:
    """同步 executor：submit 立即执行（用于断言 final_text 广播与回落）"""
    def __init__(self):
        self.submitted = []

    def submit(self, fn, *args, **kwargs):
        self.submitted.append((fn, args, kwargs))
        fn(*args, **kwargs)


class FakeDetector:
    def __init__(self):
        self.threshold = 0.25
        self.reset_calls = 0
        self.reset_cooldown_calls = 0

    def reset(self):
        self.reset_calls += 1

    def reset_cooldown(self):
        self.reset_cooldown_calls += 1


def _make_listener(*, vad_speech: bool = False, executor=None,
                   asr_text: str = "你好世界"):
    """构造最小可用的 WakeFlowListener（不调用 start()，手动注入依赖）。"""
    l = WakeFlowListener.__new__(WakeFlowListener)
    l._listen_state = "idle"
    l._listening_start_time = None
    l._silence_start_time = None
    l._vad = FakeVAD(speech=vad_speech)
    l._max_listening_seconds = 15.0
    l._silence_fallback_seconds = 2.0
    l._is_processing = False
    l._detection_history = []
    l._last_detection = None
    l._frame_queue = queue.Queue()
    l._audio_buffer = deque(maxlen=100)
    l._segment_buffer = []
    l._transcribing = False
    l._listen_epoch = 0
    l._noise_floor = None
    l._dropped_frames = 0
    l._consecutive_errors = 0
    l._last_error_type = None
    l._sample_rate = 16000
    l._running = True
    l.config = {"buffer": {"pre_trigger_seconds": 3.0}}
    l._transcribe_executor = executor or SyncExecutor()
    l._audio_processor = StubAudioProcessor(text=asr_text)
    l._detector = FakeDetector()
    l._broadcasts = []
    l._ipc = type("IPC", (), {"broadcast": lambda self, ev: l._broadcasts.append(ev)})()
    return l


def _silence_frame(dtype=np.int16, n: int = 1280) -> np.ndarray:
    return np.zeros(n, dtype=dtype)


def _voice_frame(dtype=np.int16, n: int = 1280) -> np.ndarray:
    return (np.ones(n, dtype=np.float32) * 0.5 * 32767).astype(dtype)


# ---------------------------------------------------------------------------
# 用例
# ---------------------------------------------------------------------------
def test_wakeword_enters_listening_and_broadcasts():
    """AC-2.2.1：唤醒 → listening 状态 + state_changed(listening) + wakeword_detected。"""
    l = _make_listener()
    l._on_wakeword_detected("你好助手")

    assert l._listen_state == "listening", "唤醒后应进入 listening"
    assert l._listening_start_time is not None
    assert l._segment_buffer is not None, "唤醒后应初始化整段缓冲（预喂前缓冲）"

    events = {b["event"] for b in l._broadcasts}
    assert "wakeword_detected" in events, "应广播唤醒事件"
    assert "state_changed" in events, "应广播 state_changed"
    state_events = [b for b in l._broadcasts if b["event"] == "state_changed"]
    assert state_events[-1]["state"] == "listening", "state_changed 应为 listening"
    assert state_events[-1]["wake_word"] == "你好助手"


def test_vad_silence_triggers_finalize_background_submit():
    """AC-2.2.1/2.6.1：VAD 判停（静音 ≥2s 且展示 ≥0.8s）→ 后台提交整段缓冲转写。"""
    l = _make_listener(vad_speech=False, executor=RecordingExecutor())
    l._on_wakeword_detected("你好助手")
    # 喂一帧人声（进入 listening 后累积缓冲；VAD False 也从此刻开始静音计时）
    l._process_listening_frame(_voice_frame())

    # 把静音计时与展示时间推到"已满足判停条件"
    l._silence_start_time = time.time() - 3.0   # 静音已持续 ≥ 2s
    l._listening_start_time = time.time() - 5.0  # 展示已 ≥ 0.8s
    l._process_listening_frame(_silence_frame())

    assert l._transcribing is True, "判停后应置单轮标志（转写期间忽略再次判停）"
    assert len(l._transcribe_executor.submitted) == 1, "应提交一次后台转写任务"
    fn, args, _ = l._transcribe_executor.submitted[0]
    assert fn.__name__ == "_run_transcribe_task", "后台任务应为 _run_transcribe_task"
    pcm, epoch = args
    assert isinstance(pcm, np.ndarray) and len(pcm) > 0, "提交的应为整段 PCM"
    assert epoch == l._listen_epoch, "提交应携带当前代际"


def test_transcribe_task_broadcasts_final_text_and_falls_back():
    """AC-2.2.1：后台转写完成后广播 final_text + 回落 idle + KWS 重置（方案 B）。"""
    l = _make_listener(vad_speech=False, executor=SyncExecutor())
    l._on_wakeword_detected("你好助手")
    l._process_listening_frame(_voice_frame())
    l._silence_start_time = time.time() - 3.0
    l._listening_start_time = time.time() - 5.0
    l._process_listening_frame(_silence_frame())  # 触发判停 → SyncExecutor 同步执行

    # final_text 广播
    final_events = [b for b in l._broadcasts if b["event"] == "final_text"]
    assert final_events, "转写完成应广播 final_text"
    assert final_events[-1]["text"] == "你好世界", "final_text 应含 stub 转写文本"

    # 回落 idle + 状态复位
    assert l._listen_state == "idle", "转写完成后应回落 idle"
    assert l._transcribing is False, "单轮标志应复位"
    assert l._listening_start_time is None and l._silence_start_time is None
    assert l._segment_buffer == [], "转写期间残留缓冲应清空"
    # KWS 重置（方案 B：回落时 reset + reset_cooldown）
    assert l._detector.reset_calls >= 1, "回落应重置 KWS"
    assert l._detector.reset_cooldown_calls >= 1, "回落应重置冷却期起点"

    # 历史记录回填识别文本
    assert l._detection_history and l._detection_history[-1]["text"] == "你好世界"


def test_absolute_timeout_falls_back_without_transcribe():
    """AC-2.6.1：聆听绝对超时（15s 兜底）→ 强制回落 idle，不提交转写。"""
    l = _make_listener(vad_speech=True, executor=RecordingExecutor())
    l._on_wakeword_detected("你好助手")
    # 恒有人声（VAD True），但绝对超时触发
    l._listening_start_time = time.time() - (l._max_listening_seconds + 5)
    l._process_listening_frame(_voice_frame())

    assert l._listen_state == "idle", "绝对超时应强制回落 idle"
    assert len(l._transcribe_executor.submitted) == 0, "超时回落不应提交转写"
    # 超时回落走 _fallback_to_idle：KWS 重置（方案 B）
    assert l._detector.reset_calls >= 1

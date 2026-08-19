"""实时语音转文字测试（TC-2.2.1 / TC-2.6.1）。

对应：REQ-2.2 / REQ-2.6 / AC-2.2.1 / AC-2.6.1
验证：唤醒后进入 listening，缓冲+后续音频送 ASR，实时广播 realtime_text，
静音结束广播 final_text；监听状态通过 state_changed 事件暴露。

不依赖真实麦克风：手动驱动 WakeFlowListener 的唤醒与收尾逻辑。
"""
import collections
import queue
from pathlib import Path

import numpy as np
import pytest

from asr.engine import ASREngine
from main import WakeFlowListener

ROOT = Path(__file__).resolve().parent.parent


def _require_sherpa():
    try:
        import sherpa_onnx  # noqa: F401
    except ImportError:
        pytest.skip("sherpa_onnx 未安装，跳过实时转写用例")


def _make_listener():
    """构造最小可用的 WakeFlowListener（不调用 start()，手动注入依赖）。"""
    _require_sherpa()
    l = WakeFlowListener.__new__(WakeFlowListener)
    l._listen_state = "idle"
    l._listening_start_time = None
    l._silence_start_time = None
    l._asr_stream = None
    l._is_processing = False
    l._detection_history = []
    l._last_detection = None
    l._frame_queue = queue.Queue()
    l._audio_buffer = collections.deque(maxlen=1000)
    l._capture = None
    l._detector = type("D", (), {"threshold": 0.25, "reset": lambda self: None})()
    l._running = True
    l.config = {"buffer": {"pre_trigger_seconds": 3.0}}
    l._sample_rate = 16000
    l._noise_floor = None
    l._dropped_frames = 0
    l._consecutive_errors = 0
    l._last_error_type = None
    l._hotwords_pending = False

    engine = ASREngine(
        model_dir=str(ROOT / "models" / "asr-zipformer-zh-int8"),
        endpoint_config={
            "rule1_min_trailing_silence": 2.4,
            "rule2_min_trailing_silence": 1.2,
            "rule3_min_utterance_length": 300,
        },
    )
    # 使用真实 Overlay（历史版本的裸 mock 缺 FIX-18 委托方法会导致跨层访问失败）
    from asr.offline import OfflineASR
    l._asr = OfflineASR(engine)

    # 捕获 IPC 广播
    l._broadcasts = []
    l._ipc = type("IPC", (), {"broadcast": lambda self, ev: l._broadcasts.append(ev)})()
    return l


def _load_test_pcm():
    import miniaudio
    raw = (ROOT / "models" / "asr-zipformer-zh-int8" / "test_wavs" / "1.wav").read_bytes()
    pcm = miniaudio.decode(raw, sample_rate=16000, nchannels=1,
                           output_format=miniaudio.SampleFormat.SIGNED16).samples
    return np.array(pcm, dtype=np.int16)


@pytest.mark.implemented
def test_realtime_transcribe_flow():
    """AC-2.2.1：唤醒→实时转写→静音回落 final_text；AC-2.6.1：state_changed 广播。"""
    l = _make_listener()
    pcm = _load_test_pcm()

    # 1) 唤醒
    l._on_wakeword_detected("你好助手", None)
    assert l._asr_stream is not None, "唤醒后应创建 ASR stream"
    events_after_wake = {b["event"] for b in l._broadcasts}
    assert "state_changed" in events_after_wake, "唤醒应广播 state_changed(listening)"
    assert "wakeword_detected" in events_after_wake

    # 2) listening 期间持续喂帧（复刻 _main_loop 逻辑）
    chunk = 1280
    off = 0
    realtime_count = 0
    while off < len(pcm):
        frame = pcm[off:off + chunk]
        off += chunk
        if l._asr_stream is not None:
            partial = l._asr.feed_stream(l._asr_stream, frame)
            if partial:
                realtime_count += 1
                l._ipc.broadcast({"event": "realtime_text", "text": partial, "timestamp": 0.0})

    assert realtime_count > 0, "listening 期间应产生实时 partial 文本"

    # 3) 静音回落 → finalize
    l._finalize_listening()
    assert l._asr_stream is None, "finalize 后 stream 应释放"

    final_events = [b for b in l._broadcasts if b["event"] == "final_text"]
    assert final_events, "回落 idle 应广播 final_text"
    assert final_events[-1]["text"], "final_text 应含非空识别文字"


@pytest.mark.implemented
def test_listen_state_fallback():
    """AC-2.6.1：静音 ≥2s 且展示 ≥0.8s 后回落 idle 并广播 state_changed(idle)。"""
    l = _make_listener()
    l._on_wakeword_detected("你好助手", None)

    # 模拟静音计时：直接驱动 _check_listening_fallback
    l._listening_start_time = 0.0  # 很早进入 listening
    l._silence_start_time = 0.0    # 静音已持续很久
    import time
    # 把时间戳推到“很久以前”以满足 elapsed 条件
    l._listening_start_time = time.time() - 5.0
    l._silence_start_time = time.time() - 3.0
    l._check_listening_fallback()

    assert l._listen_state == "idle", "静音超时后应回落 idle"
    last_state = [b for b in l._broadcasts if b["event"] == "state_changed"][-1]
    assert last_state["state"] == "idle"

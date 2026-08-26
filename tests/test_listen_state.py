"""监听状态指示测试（TC-2.6.1）

对应：REQ-2.6 / AC-2.6.1
测试 /api/status 的 listen_state 字段和 state_changed IPC 广播，
以及 §2.6 关键规则：idle/listening 状态转移、最短展示 0.8s、静音回落、绝对超时兜底。
"""
import time

import pytest
from httpx import AsyncClient, ASGITransport


class _MockIPC:
    """记录 broadcast 事件的假 IPC 服务端"""

    def __init__(self):
        self.events = []

    def broadcast(self, event):
        self.events.append(event)


@pytest.fixture
def dummy_listener_idle():
    """idle 状态的模拟 listener"""
    class DummyListener:
        _running = True
        _is_processing = False
        _listen_state = "idle"
        _last_detection = None
        _detection_history = []
        _ipc = None
        config = {}
    return DummyListener()


@pytest.fixture
def dummy_listener_listening():
    """listening 状态的模拟 listener"""
    class DummyListener:
        _running = True
        _is_processing = False
        _listen_state = "listening"
        _last_detection = {"wake_word": "你好助手", "confidence": None, "success": True, "timestamp": 1718612345.0}
        _detection_history = []
        _ipc = None
        config = {}
    return DummyListener()


class TestListenState:
    """测试 /api/status 的 listen_state 字段"""

    @pytest.mark.asyncio
    async def test_status_contains_listen_state_idle(self, dummy_listener_idle):
        """idle 状态时 /api/status 包含 listen_state=idle"""
        from web.server import WebServer
        server = WebServer(dummy_listener_idle, asr=None)
        transport = ASGITransport(app=server._app)
        client = AsyncClient(transport=transport, base_url="http://test")

        resp = await client.get("/api/status")
        assert resp.status_code == 200
        data = resp.json()
        assert "listen_state" in data
        assert data["listen_state"] == "idle"

    @pytest.mark.asyncio
    async def test_status_contains_listen_state_listening(self, dummy_listener_listening):
        """listening 状态时 /api/status 包含 listen_state=listening"""
        from web.server import WebServer
        server = WebServer(dummy_listener_listening, asr=None)
        transport = ASGITransport(app=server._app)
        client = AsyncClient(transport=transport, base_url="http://test")

        resp = await client.get("/api/status")
        assert resp.status_code == 200
        data = resp.json()
        assert "listen_state" in data
        assert data["listen_state"] == "listening"

    @pytest.mark.asyncio
    async def test_status_no_listener_has_idle(self):
        """listener 为 None 时 listen_state=idle（§3.1 注回退契约）"""
        from web.server import WebServer
        # WebServer.__init__ 会把 listener 写入模块级 _listener（global），
        # 传 None 即模拟"服务未启动"，无需再手动改模块全局。
        server = WebServer(None, asr=None)
        transport = ASGITransport(app=server._app)
        client = AsyncClient(transport=transport, base_url="http://test")

        resp = await client.get("/api/status")
        data = resp.json()
        assert data.get("listen_state") == "idle"


class TestStateChangedBroadcast:
    """测试 state_changed IPC 广播（由 main.py 驱动）"""

    def test_listen_state_attribute_exists(self):
        """WakeFlowListener 有 _listen_state 属性"""
        from main import WakeFlowListener
        # 不初始化（避免依赖模型），仅检查类定义
        assert hasattr(WakeFlowListener, "_listen_state") or "_listen_state" in WakeFlowListener.__init__.__code__.co_names

    def test_listen_state_constants(self):
        """监听状态常量已定义"""
        from main import SILENCE_FALLBACK_SECONDS, LISTENING_MIN_DISPLAY_SECONDS
        assert SILENCE_FALLBACK_SECONDS == 2.0
        assert LISTENING_MIN_DISPLAY_SECONDS == 0.8

    def test_set_listen_state_broadcasts(self):
        """_set_listen_state 方法会广播 state_changed"""
        from main import WakeFlowListener
        # 手动创建 listener 的必要属性，避免完整初始化
        listener = WakeFlowListener.__new__(WakeFlowListener)
        listener._listen_state = "idle"
        listener._ipc = _MockIPC()

        # 调用 _set_listen_state
        listener._set_listen_state("listening", wake_word="你好助手")

        # 验证状态变化
        assert listener._listen_state == "listening"
        # 验证 IPC 广播
        assert len(listener._ipc.events) == 1
        event = listener._ipc.events[0]
        assert event["event"] == "state_changed"
        assert event["state"] == "listening"
        assert event["wake_word"] == "你好助手"
        assert "timestamp" in event

        # 回落 idle
        listener._set_listen_state("idle")
        assert listener._listen_state == "idle"
        assert len(listener._ipc.events) == 2
        event2 = listener._ipc.events[1]
        assert event2["event"] == "state_changed"
        assert event2["state"] == "idle"
        assert event2["wake_word"] is None


def _make_fallback_listener(listen_state="listening", listening_start_delta=None,
                            silence_start_delta=None, ipc=None):
    """构造绕过 __init__ 的 WakeFlowListener（不加载任何模型/音频），
    用于驱动 _check_listening_fallback / _fallback_to_idle 的回落判定。

    listening_start_delta / silence_start_delta：距现在的秒数（None 表示未开始计时）。
    """
    from main import WakeFlowListener, SILENCE_FALLBACK_SECONDS, MAX_LISTENING_SECONDS
    listener = WakeFlowListener.__new__(WakeFlowListener)
    listener._listen_state = listen_state
    listener._listening_start_time = (
        time.time() - listening_start_delta if listening_start_delta is not None else None)
    listener._silence_start_time = (
        time.time() - silence_start_delta if silence_start_delta is not None else None)
    # 任务 14 最终评审 I-3：_check_listening_fallback 读实例配置值（与 _process_listening_frame 一致）
    listener._silence_fallback_seconds = SILENCE_FALLBACK_SECONDS
    listener._max_listening_seconds = MAX_LISTENING_SECONDS
    listener._ipc = ipc
    listener._asr_stream = None
    listener._asr = None
    listener._detector = None
    listener._detection_history = []
    listener._segment_buffer = []   # 任务 9：整段缓冲（_finalize_listening 访问）
    return listener


class TestListenStateFallback:
    """§2.6 状态转移回落判定（AC-2.6.1 + §2.6 关键规则）"""

    def test_max_listening_seconds_constant(self):
        """聆听绝对超时兜底常量存在且为正值。

        需求 §2.6 / REQ-2.9 目标为 15 秒；REQ-2.9 已落地（任务 8），
        MAX_LISTENING_SECONDS=15.0，main.py 亦配置化读取（_max_listening_seconds）。
        """
        from main import MAX_LISTENING_SECONDS
        assert isinstance(MAX_LISTENING_SECONDS, (int, float))
        assert MAX_LISTENING_SECONDS == 15.0

    def test_silence_timeout_falls_back_to_idle(self):
        """静音 ≥ SILENCE_FALLBACK_SECONDS 且展示 ≥ 最短展示 → 回落 idle，
        广播 state_changed(idle) 且重置两个计时器（§2.6 状态转移第二行）。"""
        from main import SILENCE_FALLBACK_SECONDS, LISTENING_MIN_DISPLAY_SECONDS
        ipc = _MockIPC()
        listener = _make_fallback_listener(
            listening_start_delta=LISTENING_MIN_DISPLAY_SECONDS + 1.0,  # 展示已超最短时长
            silence_start_delta=SILENCE_FALLBACK_SECONDS + 1.0,         # 静音已超阈值
            ipc=ipc,
        )

        listener._check_listening_fallback()

        assert listener._listen_state == "idle"
        assert listener._silence_start_time is None
        assert listener._listening_start_time is None
        assert len(ipc.events) == 1
        event = ipc.events[0]
        assert event["event"] == "state_changed"
        assert event["state"] == "idle"
        assert event["wake_word"] is None  # §3.2：回落 idle 时 wake_word 为 null
        assert "timestamp" in event

    def test_min_display_guard_prevents_fallback(self):
        """最短展示 0.8s 保护：即使静音已超阈值，展示未满 0.8s 也不回落、不广播。"""
        from main import SILENCE_FALLBACK_SECONDS, LISTENING_MIN_DISPLAY_SECONDS
        ipc = _MockIPC()
        listener = _make_fallback_listener(
            listening_start_delta=LISTENING_MIN_DISPLAY_SECONDS - 0.3,  # 展示不足 0.8s
            silence_start_delta=SILENCE_FALLBACK_SECONDS + 1.0,         # 静音已超阈值
            ipc=ipc,
        )

        listener._check_listening_fallback()

        assert listener._listen_state == "listening"
        assert ipc.events == []

    def test_absolute_timeout_falls_back(self):
        """绝对超时兜底：静音计时未开始（持续有声/高底噪）但总时长超限 → 强制回落 idle。"""
        from main import MAX_LISTENING_SECONDS
        ipc = _MockIPC()
        listener = _make_fallback_listener(
            listening_start_delta=MAX_LISTENING_SECONDS + 5.0,
            silence_start_delta=None,  # 一直判定"有声"，静音回落不触发
            ipc=ipc,
        )

        listener._check_listening_fallback()

        assert listener._listen_state == "idle"
        assert ipc.events and ipc.events[-1]["state"] == "idle"

    def test_set_listen_state_same_state_no_broadcast(self):
        """幂等：状态未变化时 _set_listen_state 不广播（§3.2 '状态变化'才广播）。"""
        ipc = _MockIPC()
        listener = _make_fallback_listener(listen_state="idle", ipc=ipc)

        listener._set_listen_state("idle")

        assert listener._listen_state == "idle"
        assert ipc.events == []

"""监听状态指示测试（TC-2.6.1）

对应：REQ-2.6 / AC-2.6.1
测试 /api/status 的 listen_state 字段和 state_changed IPC 广播。
"""
import pytest
from httpx import AsyncClient, ASGITransport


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
        """listener 为 None 时 listen_state=idle"""
        from web.server import WebServer
        # 不传 listener
        import web.server as ws_module
        ws_module._listener = None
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
        # 创建一个带 mock ipc 的 listener
        class MockIPC:
            def __init__(self):
                self.events = []
            def broadcast(self, event):
                self.events.append(event)

        from main import WakeFlowListener
        # 手动创建 listener 的必要属性，避免完整初始化
        listener = WakeFlowListener.__new__(WakeFlowListener)
        listener._listen_state = "idle"
        listener._ipc = MockIPC()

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

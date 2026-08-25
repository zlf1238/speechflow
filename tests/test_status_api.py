"""运行状态查询 API 测试（TC-2.4.1）。

对应：REQ-2.4 / AC-2.4.1
校验 GET /api/status 返回八个字段；服务未启动时回退值正确。
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from web.server import WebServer  # noqa: E402


def _make_listener():
    """构造一个最小 listener 桩，提供 status 路由读取的字段。"""
    return SimpleNamespace(
        _running=True,
        _is_processing=False,
        _capture=SimpleNamespace(_stream=object()),  # mic 非 None → True
        _last_detection={"wake_word": "你好助手", "confidence": None,
                         "success": True, "timestamp": 1.0},
        _detection_history=[{"wake_word": "你好助手", "confidence": None,
                             "success": True, "timestamp": 1.0}],
        _listen_state="idle",
        _dropped_frames=0,
    )


@pytest.mark.implemented
def test_status_fields():
    """TC-2.4.1：已启动状态下 /api/status 含八个字段且类型正确。"""
    server = WebServer(listener=_make_listener(), port=0)
    app = server._create_app()

    try:
        from fastapi.testclient import TestClient

        client = TestClient(app)
        resp = client.get("/api/status")
        assert resp.status_code == 200
        body = resp.json()
    except ImportError:
        pytest.skip("fastapi.testclient 不可用（需 httpx）")

    required = {"running", "is_processing", "mic", "wake_words",
                "last_detection", "history", "listen_state", "dropped_frames"}
    assert required.issubset(body.keys()), f"缺失字段: {required - set(body.keys())}"

    # 运行状态：布尔
    assert isinstance(body["running"], bool)
    assert isinstance(body["is_processing"], bool)

    # 麦克风状态
    assert body["mic"] is True  # 桩的 _stream 非 None

    # 唤醒词列表与历史：list 结构
    assert isinstance(body["wake_words"], list)
    assert isinstance(body["history"], list)

    # 监听状态：取值域 idle / listening（§2.6）
    assert body["listen_state"] in ("idle", "listening")
    assert body["listen_state"] == "idle"  # 桩值为 idle

    # 最近一次唤醒：字段契约 {wake_word, confidence, success, timestamp}，
    # confidence 恒为 null（sherpa-onnx KWS 无置信度，见 §3.1）
    assert body["last_detection"]["wake_word"] == "你好助手"
    assert body["last_detection"]["confidence"] is None
    assert body["last_detection"]["success"] is True
    assert set(body["history"][0]) == {"wake_word", "confidence", "success", "timestamp"}

    # 丢帧计数：非负整数（§3.1：满时丢最旧帧）
    assert isinstance(body["dropped_frames"], int)
    assert body["dropped_frames"] == 0


@pytest.mark.implemented
def test_status_no_listener_fallback():
    """TC-2.4.1：_listener 为 None 时回退 running=false / mic=null / last_detection=null / listen_state=idle。

    对齐需求 §3.1 注（AC-2.4.1）：服务未启动（_listener is None）时返回
    {"running": false, "mic": null, "last_detection": null, "listen_state": "idle"}。
    """
    server = WebServer(listener=None, port=0)
    app = server._create_app()

    try:
        from fastapi.testclient import TestClient

        client = TestClient(app)
        resp = client.get("/api/status")
        assert resp.status_code == 200
        body = resp.json()
    except ImportError:
        pytest.skip("fastapi.testclient 不可用（需 httpx）")

    assert body["running"] is False
    assert body["mic"] is None
    assert body["last_detection"] is None
    # §3.1 注：未启动时监听状态回退为 idle（补齐 listen_state 断言）
    assert body["listen_state"] == "idle"

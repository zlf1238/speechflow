"""测试 /ws/asr WebSocket 桥接（需求 §3.1 形态 B）

验证 IPC 广播的实时转写事件能被桥接为 WebSocket 事件：
  - IPC ``wakeword_detected`` -> WS ``wakeword``
  - IPC ``realtime_text``      -> WS ``asr_partial``
  - IPC ``final_text``         -> WS ``asr_result``
"""
import time
import threading

import pytest
from fastapi.testclient import TestClient

from web.server import WebServer
from utils.ipc import IPCServer


@pytest.fixture
def ipc_ws_pair():
    ipc = IPCServer(port=19700)
    ipc.start()
    ws = WebServer(listener=None, asr=None, ipc=ipc, port=19701)
    app = ws._app
    yield ipc, app
    ipc.stop()


def test_ws_asr_bridge(ipc_ws_pair):
    ipc, app = ipc_ws_pair

    results = {"connected": False, "wakeword": [], "asr_partial": [], "asr_result": []}
    expected = 6  # connected + wakeword + 3 partial + 1 result
    stop = False

    def listen():
        with TestClient(app) as client:
            with client.websocket_connect("/ws/asr") as sock:
                count = 0
                while count < expected and not stop:
                    msg = sock.receive_json()
                    count += 1
                    ev = msg.get("event")
                    if ev == "connected":
                        results["connected"] = True
                    elif ev == "asr_partial":
                        results["asr_partial"].append(msg.get("text"))
                    elif ev == "asr_result":
                        results["asr_result"].append(msg.get("text"))
                    elif ev == "wakeword":
                        results["wakeword"].append(msg.get("wake_word"))

    t = threading.Thread(target=listen, daemon=True)
    t.start()
    time.sleep(1.0)

    ipc.broadcast({"event": "wakeword_detected", "wake_word": "你好助手", "timestamp": time.time()})
    time.sleep(0.3)
    ipc.broadcast({"event": "realtime_text", "text": "今天", "timestamp": time.time()})
    time.sleep(0.2)
    ipc.broadcast({"event": "realtime_text", "text": "今天天气", "timestamp": time.time()})
    time.sleep(0.2)
    ipc.broadcast({"event": "realtime_text", "text": "今天天气不错", "timestamp": time.time()})
    time.sleep(0.3)
    ipc.broadcast({"event": "final_text", "text": "今天天气不错", "timestamp": time.time()})
    time.sleep(0.5)

    stop = True
    t.join(timeout=3.0)

    assert results["connected"], "WS 未收到 connected 事件"
    assert "你好助手" in results["wakeword"], f"未收到 wakeword: {results['wakeword']}"
    assert results["asr_partial"] == ["今天", "今天天气", "今天天气不错"], \
        f"asr_partial 序列错误: {results['asr_partial']}"
    assert results["asr_result"] == ["今天天气不错"], \
        f"asr_result 错误: {results['asr_result']}"

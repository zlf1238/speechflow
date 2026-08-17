"""IPC 广播测试（TC-2.5.1）。

对应：REQ-2.5 / AC-2.5.1
校验 IPCServer.broadcast 将 JSON 行推送给已连接客户端，且客户端断开不影响其他客户端。
"""
import json
import socket
import threading
import time

import pytest

from utils.ipc import IPCServer


def _recv_line(sock, timeout=2.0):
    """从 socket 读取一行（以 \\n 结尾）。"""
    sock.settimeout(timeout)
    buf = b""
    while not buf.endswith(b"\n"):
        chunk = sock.recv(4096)
        if not chunk:
            break
        buf += chunk
    return buf.decode("utf-8")


@pytest.mark.implemented
def test_ipc_broadcast():
    """TC-2.5.1：broadcast 推送 JSON 行给所有已连客户端。"""
    server = IPCServer(port=19539)
    server.start()
    try:
        c1 = socket.create_connection(("127.0.0.1", 19539))
        c2 = socket.create_connection(("127.0.0.1", 19539))
        time.sleep(0.2)  # 等 accept 线程收连接

        event = {"event": "wakeword_detected", "wake_word": "你好助手", "timestamp": 1.0}
        server.broadcast(event)
        time.sleep(0.2)

        line1 = _recv_line(c1)
        line2 = _recv_line(c2)
        for line in (line1, line2):
            obj = json.loads(line)
            assert obj["event"] == "wakeword_detected"
            assert obj["wake_word"] == "你好助手"
        c1.close()
        c2.close()
    finally:
        server.stop()


@pytest.mark.implemented
def test_ipc_client_disconnect_isolated():
    """TC-2.5.1：断开一个客户端后，broadcast 仍正常推给其他客户端。"""
    server = IPCServer(port=19538)
    server.start()
    try:
        good = socket.create_connection(("127.0.0.1", 19538))
        bad = socket.create_connection(("127.0.0.1", 19538))
        time.sleep(0.2)

        bad.close()  # 模拟客户端异常断开
        time.sleep(0.2)

        server.broadcast({"event": "wakeword_detected", "wake_word": "x", "timestamp": 2.0})
        time.sleep(0.2)

        # good 客户端仍应收到，且不抛异常
        line = _recv_line(good)
        assert json.loads(line)["event"] == "wakeword_detected"
        good.close()
    finally:
        server.stop()

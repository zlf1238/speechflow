"""IPC 服务器模块：通过本地 TCP socket 广播事件给外部 UI 进程

协议：
  - 传输层：TCP，绑定 127.0.0.1（仅本地）
  - 消息格式：JSON 文本行（以 \\n 分隔）
  - 方向：单向广播（服务端 → 客户端）

事件列表：
  - wakeword_detected: 唤醒词命中
  - asr_result: ASR 识别完成（预留）
"""

import json
import logging
import socket
import threading
import time
from typing import Any

logger = logging.getLogger("wakeflow.ipc")


class IPCServer:
    """IPC 服务器，在后台线程中接受客户端连接并广播事件"""

    # 客户端 socket 收发超时：慢客户端（只连不发/半开连接）sendall 超时被剔除，
    # 避免阻塞主循环的广播调用方。
    CLIENT_SOCKET_TIMEOUT = 2.0

    def __init__(self, port: int = 19530):
        self.port = port
        self._clients: list[socket.socket] = []
        # 进程内回调订阅：供 Web WebSocket 等不需要 TCP 连接的组件订阅广播
        self._subscribers: list[callable] = []
        self._lock = threading.Lock()
        self._server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server.bind(("127.0.0.1", port))
        self._server.listen(5)
        self._server.settimeout(1.0)  # 1 秒超时，使 accept 可中断
        self._running = False

    def subscribe(self, callback):
        """注册一个进程内广播订阅回调

        参数:
            callback: 形如 ``callback(event: dict) -> None`` 的可调用对象。
                      收到每条 broadcast 事件时同步调用。

        返回:
            一个取消订阅函数，调用后该回调不再接收事件。
        """
        with self._lock:
            self._subscribers.append(callback)

        def unsubscribe():
            with self._lock:
                if callback in self._subscribers:
                    self._subscribers.remove(callback)

        return unsubscribe

    def start(self):
        """启动后台接受线程"""
        self._running = True
        thread = threading.Thread(target=self._accept_loop, daemon=True, name="ipc-accept")
        thread.start()
        logger.info("IPC 服务器已启动，端口 %d", self.port)

    def stop(self):
        """停止服务"""
        self._running = False
        # 关闭所有客户端连接（锁内快照 + 清空，避免与 accept/broadcast 竞态）
        with self._lock:
            clients = list(self._clients)
            self._clients.clear()
        for c in clients:
            try:
                c.close()
            except Exception:
                pass
        try:
            self._server.close()
        except Exception:
            pass
        logger.info("IPC 服务器已停止")

    def broadcast(self, event: dict[str, Any]):
        """向所有已连接的客户端及进程内订阅者广播事件

        参数:
            event: 事件字典，必须包含 "event" 字段
        """
        message = (json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8")
        # ── 进程内订阅者（同步回调；锁内仅拷贝列表，回调在锁外执行）──
        with self._lock:
            subscribers = list(self._subscribers)
        for cb in subscribers:
            try:
                cb(event)
            except Exception as e:
                logger.warning("IPC 订阅回调异常: %s", e)
        # ── TCP 客户端广播（锁内快照列表，锁外逐个发送，避免持锁阻塞与遍历竞态）──
        with self._lock:
            clients = list(self._clients)
        dead: list[socket.socket] = []
        for c in clients:
            try:
                c.sendall(message)
            except Exception:
                dead.append(c)
        # 清理已断开的客户端（锁内移除；stop() 已清空时忽略 ValueError）
        if dead:
            with self._lock:
                for c in dead:
                    try:
                        self._clients.remove(c)
                    except ValueError:
                        pass
                    try:
                        c.close()
                    except Exception:
                        pass

    def _accept_loop(self):
        """后台线程：持续接受客户端连接"""
        while self._running:
            try:
                conn, addr = self._server.accept()
                conn.settimeout(self.CLIENT_SOCKET_TIMEOUT)
                with self._lock:
                    self._clients.append(conn)
                logger.debug("IPC 客户端已连接: %s", addr)
            except socket.timeout:
                continue
            except Exception as e:
                if self._running:
                    logger.warning("IPC 接受连接异常: %s", e)
                    # 非超时异常（如瞬时 fd 耗尽）防 busy-loop：短暂退避
                    time.sleep(0.1)

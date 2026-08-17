"""唤醒词 Web API 测试（TC-2.1.3）。

对应：REQ-2.1 / REQ-2.4 / AC-2.1.2
校验 GET /api/wakewords 实际返回结构为 {"wake_words":[{name, active}]}。
"""
import sys
from pathlib import Path

import pytest

# 复用 web/server 中的关键词加载逻辑做单元校验（不启动 uvicorn）
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from web.server import _load_keywords_from_file  # noqa: E402


@pytest.mark.implemented
def test_wakewords_list_shape():
    """TC-2.1.3：GET /api/wakewords 返回对象包裹的数组结构。"""
    # 直接调用底层加载函数（与路由 get_wakewords 同源）
    wake_words = _load_keywords_from_file()

    assert isinstance(wake_words, list), "wake_words 应为列表"
    if wake_words:  # 线上 keywords.txt 非空时校验元素结构
        for item in wake_words:
            assert isinstance(item, dict), "每个唤醒词应为对象"
            assert "name" in item and isinstance(item["name"], str)
            assert "active" in item and isinstance(item["active"], bool)


@pytest.mark.implemented
def test_wakewords_api_response_shape():
    """TC-2.1.3：路由返回体为 {"wake_words": [...]} 对象（非裸数组）。"""
    from web.server import WebServer

    # 构造 WebServer 但不启动后台线程（start() 才会起 uvicorn）
    server = WebServer(listener=None, port=0)
    app = server._create_app()

    # 用 FastAPI TestClient 直接调用路由（不绑定端口）
    try:
        from fastapi.testclient import TestClient

        client = TestClient(app)
        resp = client.get("/api/wakewords")
        assert resp.status_code == 200
        body = resp.json()
        assert isinstance(body, dict), "响应体应为对象"
        assert "wake_words" in body, "响应体必须含 wake_words 键"
        assert isinstance(body["wake_words"], list)
    except ImportError:
        pytest.skip("fastapi.testclient 不可用（需 httpx）")

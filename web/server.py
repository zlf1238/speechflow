"""Web 管理服务：FastAPI 应用 + API 路由 + WebSocket 唤醒词管理 + 录音转写"""

import asyncio
import json
import logging
import os
import threading
from pathlib import Path
from typing import Optional, Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse

logger = logging.getLogger("wakeflow.web")

# 项目根目录：统一从 utils.paths 引用（目录结构调整只改一处）
from utils.paths import PROJECT_ROOT as ROOT_DIR
KEYWORDS_FILE = str(ROOT_DIR / "models" / "keywords.txt")
WORDS_STATE_FILE = str(ROOT_DIR / "models" / "wakewords_state.json")

# 全局引用，由 main.py 启动时设置
_listener: Optional[Any] = None
_asr: Optional[Any] = None  # AudioProcessor 实例（transcribe_bytes 入口），由 main.py 注入

# 合法音频格式扩展名 + content-type
ALLOWED_EXTENSIONS = {".wav", ".mp3"}
ALLOWED_CONTENT_TYPES = {
    "audio/wav", "audio/x-wav", "audio/wave",
    "audio/mpeg", "audio/mp3", "audio/x-mpeg",
}

# 文件大小上限（25 MB = 26214400 字节）
MAX_FILE_SIZE = 26214400

# preprocess / source / keep / model 合法取值
VALID_MODEL = {"auto", "standard", "enhanced"}
VALID_PREPROCESS = {"auto", "none"}   # 裁决 A：l0/l0l1 已废弃（§3.5）
VALID_SOURCE = {"web", "service"}
VALID_KEEP = {"true", "false"}


def _sensitivity_to_threshold(sensitivity: float) -> float:
    """sensitivity（UI 1-10）→ KWS 阈值（0.50~0.10，越低越灵敏）

    设置页"唤醒灵敏度"滑块接线：1→0.50，10→0.10，线性映射并截断到 [0.05, 0.5]。
    """
    s = max(1.0, min(10.0, float(sensitivity)))
    return round(0.5 - (s - 1.0) * (0.4 / 9.0), 3)


def _resolve_microphone_device(name: str) -> Optional[int]:
    """按设备名称解析 sounddevice 输入设备索引；解析失败返回 None（自动选择）"""
    if not name or not name.strip():
        return None
    try:
        import sounddevice as sd
        for i, dev in enumerate(sd.query_devices()):
            if dev["name"] == name.strip() and dev.get("max_input_channels", 0) > 0:
                return i
    except Exception as e:
        logger.warning("解析麦克风设备失败，回退自动选择: %s", e)
    return None


def _parse_keywords_raw() -> list[dict]:
    """解析 keywords.txt 为 [{name, line}]（不含 active），line 为文件原始行"""
    keywords_file = KEYWORDS_FILE
    if not os.path.exists(keywords_file):
        return []
    items = []
    with open(keywords_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if "@" in line:
                display = line.split("@", 1)[1].strip()
            else:
                display = line
            items.append({"name": display, "line": line})
    return items


def _load_keywords_from_file() -> list[dict]:
    """从 keywords.txt 读取唤醒词列表（兼容旧调用，全部标记为 active）"""
    return [{"name": it["name"], "active": True} for it in _parse_keywords_raw()]


# 唤醒词权威状态文件：[{name, line, active}]，由本服务维护；
# keywords.txt 由该状态生成（仅写入 active 行）并热加载给检测器。


def _load_wakewords_state() -> list[dict]:
    """读取唤醒词权威状态；首次运行时从 keywords.txt 初始化为全 active。"""
    if os.path.exists(WORDS_STATE_FILE):
        try:
            with open(WORDS_STATE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                return data
        except Exception as e:
            logger.warning("读取唤醒词状态失败，回退 keywords.txt: %s", e)
    # 初始化：keywords.txt 全部视为 active
    return [
        {"name": it["name"], "line": it["line"], "active": True}
        for it in _parse_keywords_raw()
    ]


def _save_wakewords_state(items: list[dict]):
    tmp = WORDS_STATE_FILE + ".tmp"
    # newline="\n"：Windows/WSL 统一写 LF，避免 JSON 文件行尾被来回改写
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)
    os.replace(tmp, WORDS_STATE_FILE)


def _sync_keywords_file(items: list[dict]):
    """依据状态把 active 的词写回 keywords.txt，并热加载检测器使之立即生效。"""
    keywords_file = KEYWORDS_FILE
    active_lines = [it["line"] for it in items if it.get("active", True)]
    tmp = keywords_file + ".tmp"
    # newline="\n"：Windows/WSL 统一写 LF，避免 keywords.txt 行尾被来回改写
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        if active_lines:
            f.write("\n".join(active_lines) + "\n")
        else:
            f.write("")
    os.replace(tmp, keywords_file)
    if _listener and getattr(_listener, "_detector", None):
        try:
            _listener._detector.reload_keywords()
        except Exception as e:
            logger.error("关键词热加载失败: %s", e)


def _wakewords_for_api() -> list[dict]:
    """返回前端所需的 [{name, active}]，来自权威状态文件。"""
    return [
        {"name": it["name"], "active": it.get("active", True)}
        for it in _load_wakewords_state()
    ]


def _merge_keywords_into_state():
    """把 keywords.txt 中的词同步进权威状态（新增词默认 active），并写回状态文件。"""
    items = _load_wakewords_state()
    existing = {it["name"] for it in items}
    changed = False
    for raw in _parse_keywords_raw():
        if raw["name"] not in existing:
            items.append({"name": raw["name"], "line": raw["line"], "active": True})
            existing.add(raw["name"])
            changed = True
    if changed:
        _save_wakewords_state(items)
    return items


class WebServer:
    """Web 管理服务器"""

    def __init__(self, listener, asr=None, ipc=None, host: str = "127.0.0.1", port: int = 19531):
        global _listener, _asr
        _listener = listener
        _asr = asr
        self.host = host
        self.port = port
        self._ipc = ipc
        self._app = self._create_app()
        self._server = None

    def _create_app(self):
        """创建 FastAPI 应用"""
        app = FastAPI(title="智能语音控制台")

        @app.get("/", response_class=HTMLResponse)
        async def index():
            """返回管理界面：优先返回构建后的 Vue 应用，缺失时回退旧模板"""
            static_index = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "static_dist", "index.html",
            )
            if os.path.exists(static_index):
                with open(static_index, "r", encoding="utf-8") as f:
                    return f.read()
            # 兜底：尚未构建时仍提供旧版单页后台
            legacy = os.path.join(os.path.dirname(__file__), "templates", "index.html")
            with open(legacy, "r", encoding="utf-8") as f:
                return f.read()

        @app.get("/api/status")
        async def get_status():
            """获取运行状态"""
            global _listener
            if _listener is None:
                return {
                    "running": False,
                    "mic": None,
                    "last_detection": None,
                    "listen_state": "idle",
                    "wake_words": _wakewords_for_api(),
                }

            return {
                "running": _listener._running,
                "is_processing": _listener._is_processing,
                "mic": getattr(getattr(_listener, "_capture", None), "_stream", None) is not None,
                "wake_words": _wakewords_for_api(),
                "last_detection": getattr(_listener, "_last_detection", None),
                "history": list(getattr(_listener, "_detection_history", [])),
                "listen_state": getattr(_listener, "_listen_state", "idle"),
                "dropped_frames": getattr(_listener, "_dropped_frames", 0),
            }

        @app.get("/api/config")
        async def get_config():
            """获取当前配置"""
            global _listener
            if _listener is None:
                return {}
            return _listener.config

        @app.post("/api/config")
        async def update_config(data: dict):
            """更新配置（deep-merge + 设置项接线，绝不整体替换）

            1. 白名单 deep-merge，保留 buffer/sherpa 等运行时键
               （曾因整体替换导致唤醒链路 KeyError 静默失效，见 FIX-01）；
            2. sensitivity（UI 1-10）→ wake_word.threshold，并热更新 KWS；
            3. microphone（设备名）→ audio.device（索引）；
            4. autosave → audio.autosave_default（transcribe 默认 keep）。
            """
            global _listener
            if _listener is None:
                return {"success": False, "error": "服务未启动"}

            try:
                from utils.config import save_config, merge_config_update

                merged = merge_config_update(_listener.config, data)
                notes: list[str] = []

                # sensitivity（UI 1-10）→ KWS 阈值
                if "sensitivity" in data:
                    threshold = _sensitivity_to_threshold(data["sensitivity"])
                    merged.setdefault("wake_word", {})["threshold"] = threshold

                # microphone（设备名）→ audio.device（索引）
                if "microphone" in data:
                    dev_index = _resolve_microphone_device(data["microphone"] or "")
                    merged.setdefault("audio", {})["device"] = dev_index

                # autosave → transcribe 默认 keep
                if "autosave" in data:
                    merged.setdefault("audio", {})["autosave_default"] = bool(data["autosave"])

                save_config(_listener._config_path, merged)
                _listener.config = merged
                logger.info("配置已更新")

                # 立即应用 KWS 阈值（热更新；失败不阻断保存）
                if "sensitivity" in data and _listener._detector is not None:
                    try:
                        new_threshold = merged["wake_word"]["threshold"]
                        _listener._detector.set_threshold(new_threshold)
                        notes.append(f"唤醒灵敏度已生效（阈值 {new_threshold}）")
                    except Exception as e:
                        logger.warning("KWS 阈值热更新失败: %s", e)

                # 设备变更需重启音频捕获才能生效
                if "microphone" in data:
                    notes.append("麦克风变更将在音频重启后生效")

                message = "配置已保存"
                if notes:
                    message += "；" + "；".join(notes)
                return {"success": True, "message": message}
            except Exception as e:
                logger.error("配置更新失败: %s", e)
                return {"success": False, "error": str(e)}

        @app.get("/api/wakewords")
        async def get_wakewords():
            """获取唤醒词列表（来自权威状态文件，含 active）"""
            return {"wake_words": _wakewords_for_api()}

        @app.post("/api/wakewords/toggle")
        async def toggle_wakeword(data: dict):
            """启用/停用唤醒词：更新权威状态、同步 keywords.txt 并热加载检测器"""
            global _listener
            name = (data.get("name") or "").strip()
            active = bool(data.get("active", True))
            if not name:
                return {"success": False, "error": "唤醒词名称不能为空"}

            items = _load_wakewords_state()
            found = False
            for it in items:
                if it["name"] == name:
                    it["active"] = active
                    found = True
                    break
            if not found:
                return {"success": False, "error": f"未找到唤醒词「{name}」"}

            _save_wakewords_state(items)
            _sync_keywords_file(items)
            logger.info("唤醒词「%s」已%s", name, "启用" if active else "停用")
            return {"success": True, "wake_words": _wakewords_for_api()}

        @app.delete("/api/wakewords/{name}")
        async def delete_wakeword(name: str):
            """删除唤醒词（从权威状态与 keywords.txt 移除）"""
            global _listener
            decoded = name
            items = _load_wakewords_state()
            new_items = [it for it in items if it["name"] != decoded]
            if len(new_items) == len(items):
                return {"success": False, "error": f"未找到唤醒词「{decoded}」"}
            _save_wakewords_state(new_items)
            _sync_keywords_file(new_items)
            logger.info("唤醒词「%s」已删除", decoded)
            return {"success": True, "deleted": True, "wake_words": _wakewords_for_api()}

        @app.websocket("/ws/train")
        async def train_websocket(websocket: WebSocket):
            """WebSocket：添加唤醒词（文本输入模式）"""
            global _listener
            await websocket.accept()
            logger.info("WebSocket 唤醒词管理连接已建立")

            try:
                data = await websocket.receive_json()
                wake_word = data.get("wake_word", "").strip()
                if not wake_word:
                    await websocket.send_json({"event": "error", "message": "唤醒词不能为空"})
                    return

                if _listener and _listener._detector:
                    try:
                        added = _listener._detector.add_keyword_chinese(wake_word)
                        # 同步权威状态并写回 keywords.txt（active 行）
                        items = _merge_keywords_into_state()
                        _sync_keywords_file(items)
                        if added:
                            await websocket.send_json({
                                "event": "complete",
                                "message": f"✅ 唤醒词「{wake_word}」已添加，立即生效",
                            })
                        else:
                            await websocket.send_json({
                                "event": "complete",
                                "message": f"ℹ️ 唤醒词「{wake_word}」已存在，无需重复添加",
                            })
                    except Exception as e:
                        await websocket.send_json({"event": "error", "message": str(e)})
                else:
                    await websocket.send_json({"event": "error", "message": "检测器未就绪"})

            except WebSocketDisconnect:
                logger.info("WebSocket 唤醒词管理连接已断开")
            except Exception as e:
                logger.error("唤醒词管理异常: %s", e, exc_info=True)
                try:
                    await websocket.send_json({"event": "error", "message": str(e)})
                except Exception:
                    pass

        @app.post("/api/transcribe")
        async def transcribe(
            file: UploadFile = File(...),
            preprocess: str = Form("auto"),
            model: str = Form("auto"),
            source: str = Form("web"),
            keep: str = Form("false"),
            language: str = Form("zh"),
        ):
            """录音文件转写接口

            校验顺序固定：格式 → 大小 → 读取解码 → 预处理 → ASR
            错误码严格对齐需求 §3.1：415/413/400/422/503
            """
            global _asr, _listener

            # ── 1. 参数校验（422）──
            if preprocess not in VALID_PREPROCESS:
                raise HTTPException(status_code=422, detail=f"preprocess 取值非法: '{preprocess}'，合法取值: {VALID_PREPROCESS}")
            if model not in VALID_MODEL:
                raise HTTPException(status_code=422,
                                    detail=f"model 取值非法: '{model}'，合法取值: {VALID_MODEL}")
            if source not in VALID_SOURCE:
                raise HTTPException(status_code=422, detail=f"source 取值非法: '{source}'，合法取值: {VALID_SOURCE}")
            if keep not in VALID_KEEP:
                raise HTTPException(status_code=422, detail=f"keep 取值非法: '{keep}'，合法取值: {VALID_KEEP}")
            # §3.8.2 互斥：preprocess=none（跳过标准化）与 model=enhanced（增强级）互斥——
            # 增强级输入须为标准化后 16kHz float32 单声道，none 直送不满足契约
            if preprocess == "none" and model == "enhanced":
                raise HTTPException(
                    status_code=422,
                    detail="preprocess=none 与 model=enhanced 互斥（增强级要求已标准化的输入）",
                )

            # ── 2. 格式校验（415）── 按扩展名 + content-type 判定
            filename = file.filename or ""
            ext = Path(filename).suffix.lower()
            content_type = file.content_type or ""

            if ext not in ALLOWED_EXTENSIONS and content_type not in ALLOWED_CONTENT_TYPES:
                raise HTTPException(
                    status_code=415,
                    detail=f"不支持的音频格式: '{ext or content_type}'，仅支持 MP3/WAV",
                )

            # ── 3. 大小前置拦截（413）：优先用 content-length 头，避免先整读内存再校验 ──
            content_length = file.headers.get("content-length")
            if content_length:
                try:
                    if int(content_length) > MAX_FILE_SIZE:
                        raise HTTPException(
                            status_code=413,
                            detail=f"文件过大（Content-Length {content_length} 字节，上限 {MAX_FILE_SIZE} 字节）",
                        )
                except (ValueError, TypeError):
                    pass  # 头不可解析时回退流式计数

            # ── 4. 读取文件内容（流式分块读取并计数，超限提前中断，不整读内存）──
            try:
                raw = bytearray()
                while True:
                    chunk = await file.read(1 << 20)  # 1MB/块
                    if not chunk:
                        break
                    raw.extend(chunk)
                    if len(raw) > MAX_FILE_SIZE:
                        raise HTTPException(
                            status_code=413,
                            detail=f"文件过大（超过 {MAX_FILE_SIZE} 字节上限）",
                        )
            except HTTPException:
                raise
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"读取上传文件失败: {e}")

            if len(raw) == 0:
                raise HTTPException(status_code=400, detail="上传文件为空")
            raw = bytes(raw)  # bytearray → bytes（miniaudio.decode 需要 cdata 兼容类型）

            # ── 5. ASR 引擎就绪校验（503）── 必须在大小校验之后（需求 §3.1 顺序）
            if _asr is None:
                raise HTTPException(status_code=503, detail="识别引擎未就绪（模型加载失败或尚未初始化）")

            # ── 6. 转写 ──
            # keep：显式传 true/false 时以请求为准；未显式开启时取设置页 autosave 默认值
            keep_flag = (keep == "true")
            if not keep_flag and _listener is not None:
                keep_flag = bool(_listener.config.get("audio", {}).get("autosave_default", False))
            try:
                result = _asr.transcribe_bytes(
                    raw=raw,
                    preprocess=preprocess,
                    source=source,
                    keep=keep_flag,
                    original_name=filename,
                    model=model,
                )
            except DecodeError as e:
                # 解码失败 → 400
                raise HTTPException(status_code=400, detail=f"音频解码失败: {e}")
            except Exception as e:
                logger.error("转写异常: %s", e, exc_info=True)
                raise HTTPException(status_code=500, detail=f"转写失败: {e}")

            # ── 7. 成功后广播 IPC asr_result ──
            if _listener and _listener._ipc:
                _listener._ipc.broadcast({
                    "event": "asr_result",
                    "wake_word": None,  # 文件转写无唤醒词
                    "text": result["text"],
                    "duration_seconds": result["duration"],
                    "timestamp": time.time(),
                })

            return JSONResponse(content=result)

        @app.websocket("/ws/asr")
        async def asr_websocket(websocket: WebSocket):
            """WebSocket：实时转写推送（需求 §3.1 形态 B）

            桥接 IPC 广播的实时转写事件到网页：
              - IPC ``realtime_text``  → WS ``asr_partial``（聆听中逐字更新）
              - IPC ``final_text``     → WS ``asr_result``（一句话结束的最终文本）
              - IPC ``asr_result``     → WS ``asr_result``（文件转写结果，wake_word=None）
              - IPC ``wakeword_detected`` → WS ``wakeword``（通知页面进入聆听态）

            网页通过该通道在「💬 实时转写」卡片中实时显示唤醒后的识别结果。
            """
            global _listener
            await websocket.accept()
            logger.info("WebSocket 实时转写连接已建立")

            # 通过 IPC 订阅回调，把事件用 run_coroutine_threadsafe 调度到本连接的
            # 事件循环发送（IPC 广播在主线程，WS 在 asyncio 循环，必须跨线程调度）
            ipc = self._ipc
            loop = asyncio.get_running_loop()
            unsubscribe = None

            def _on_event(event: dict):
                if not isinstance(event, dict):
                    return
                ev = event.get("event")
                item = None
                if ev == "realtime_text":
                    item = {
                        "event": "asr_partial",
                        "text": event.get("text", ""),
                        "wake_word": event.get("wake_word"),
                        "timestamp": event.get("timestamp"),
                    }
                elif ev == "final_text":
                    item = {
                        "event": "asr_result",
                        "text": event.get("text", ""),
                        "wake_word": None,
                        "timestamp": event.get("timestamp"),
                    }
                elif ev == "asr_result":
                    item = {
                        "event": "asr_result",
                        "text": event.get("text", ""),
                        "wake_word": event.get("wake_word"),
                        "duration_seconds": event.get("duration_seconds"),
                        "timestamp": event.get("timestamp"),
                    }
                elif ev == "wakeword_detected":
                    item = {
                        "event": "wakeword",
                        "wake_word": event.get("wake_word"),
                        "timestamp": event.get("timestamp"),
                    }
                if item is None:
                    return
                # 跨线程把发送协程提交到 WS 所在事件循环
                asyncio.run_coroutine_threadsafe(
                    _send(item), loop
                )

            async def _send(item: dict):
                try:
                    await websocket.send_json(item)
                except Exception:
                    pass

            try:
                if ipc is not None:
                    unsubscribe = ipc.subscribe(_on_event)
                # 通知前端已就绪
                await websocket.send_json({"event": "connected"})

                # 保持连接：等待客户端断开（数据由订阅回调异步推送）
                while True:
                    try:
                        await websocket.receive_text()
                    except WebSocketDisconnect:
                        break
                    except Exception:
                        break
            except WebSocketDisconnect:
                logger.info("WebSocket 实时转写连接已断开")
            except Exception as e:
                logger.error("WebSocket 实时转写异常: %s", e, exc_info=True)
            finally:
                if unsubscribe is not None:
                    unsubscribe()

        # 托管构建后的前端静态资源（Vite 产物），仅当 static_dist 存在时挂载
        static_assets = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "static_dist", "assets",
        )
        if os.path.isdir(static_assets):
            from fastapi.staticfiles import StaticFiles
            app.mount("/assets", StaticFiles(directory=static_assets), name="assets")

        return app

    def set_ipc(self, ipc):
        """在 IPC 服务器启动后注入实例，使 /ws/asr 能订阅实时转写事件

        由于 main.py 中 WebServer 先于 IPCServer 创建（self._ipc 当时为 None），
        需待 IPC 就绪后回填，否则 WS 订阅会跳过。
        """
        self._ipc = ipc

    def start(self):
        """在后台线程启动 Web 服务器"""
        import uvicorn

        def run():
            uvicorn.run(
                self._app,
                host=self.host,
                port=self.port,
                log_level="warning",
            )

        thread = threading.Thread(target=run, daemon=True, name="web-server")
        thread.start()
        logger.info("Web 管理后台已启动: http://%s:%d", self.host, self.port)


# 需要导入 time 和 DecodeError（在 transcribe 路由中使用）
import time
from asr.exceptions import DecodeError

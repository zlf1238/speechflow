"""录音文件转写测试（TC-2.3.1）

对应：REQ-2.3 / AC-2.3.1
测试 POST /api/transcribe 的校验顺序、错误码和成功转写。
"""
import io
import struct
from pathlib import Path

import pytest
import numpy as np
from httpx import AsyncClient, ASGITransport

ROOT = Path(__file__).resolve().parent.parent

# 构建 WAV 字节流的辅助函数
def _make_wav_bytes(duration: float = 1.0, sample_rate: int = 16000, channels: int = 1) -> bytes:
    """生成一段含正弦波的 WAV 文件字节流"""
    n_samples = int(duration * sample_rate)
    # 生成 440Hz 正弦波作为测试音频
    t = np.linspace(0, duration, n_samples, dtype=np.float32)
    signal = np.sin(2 * np.pi * 440 * t) * 0.5  # 440Hz, 峰值0.5
    pcm = np.clip(signal * 32767, -32768, 32767).astype(np.int16)
    data = pcm.tobytes()
    data_size = len(data)

    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_size,
        b"WAVE",
        b"fmt ",
        16,
        1,          # PCM
        channels,
        sample_rate,
        sample_rate * channels * 2,
        channels * 2,
        16,
        b"data",
        data_size,
    )
    return header + data


@pytest.fixture
def wav_file():
    """1 秒正弦波 WAV 文件字节流"""
    return _make_wav_bytes(duration=1.0)


@pytest.fixture
def wav_file_5s():
    """5 秒正弦波 WAV 文件字节流"""
    return _make_wav_bytes(duration=5.0)


@pytest.fixture
def dummy_listener():
    """创建一个模拟的 listener 对象（含 listen_state、ipc 等）"""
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
def app_with_asr(dummy_listener):
    """创建注入了 ASR 的 FastAPI 应用"""
    from web.server import WebServer
    # 尝试创建真实的 AudioProcessor（任务 10：删除 OfflineASR 中间层，
    # WebServer 直接注入 AudioProcessor；模型可能不存在则跳过）
    try:
        from asr.processor import AudioProcessor
        model_dir = str(ROOT / "models" / "paraformer-zh")
        asr = AudioProcessor(model_dir=model_dir)
    except Exception:
        asr = None  # 模型不可用时 asr=None，测试 503 场景

    server = WebServer(dummy_listener, asr=asr)
    return server._app


@pytest.fixture
def app_no_asr(dummy_listener):
    """创建无 ASR 的 FastAPI 应用（测试 503 场景）"""
    from web.server import WebServer
    server = WebServer(dummy_listener, asr=None)
    return server._app


# ── 错误码测试 ──

class TestTranscribeErrors:
    """测试校验顺序和错误码"""

    @pytest.mark.asyncio
    async def test_415_unsupported_format(self, app_no_asr):
        """415：非 MP3/WAV 格式"""
        transport = ASGITransport(app=app_no_asr)
        client = AsyncClient(transport=transport, base_url="http://test")
        # 上传一个 .txt 文件
        resp = await client.post(
            "/api/transcribe",
            files={"file": ("test.txt", b"hello world", "text/plain")},
            data={"preprocess": "auto", "source": "web", "keep": "false"},
        )
        assert resp.status_code == 415

    @pytest.mark.asyncio
    async def test_413_file_too_large(self, app_no_asr):
        """413：文件 > 25MB"""
        transport = ASGITransport(app=app_no_asr)
        client = AsyncClient(transport=transport, base_url="http://test")
        # 创建一个超过 25MB 的假 WAV 文件
        large_data = b"\x00" * (26214400 + 1)
        resp = await client.post(
            "/api/transcribe",
            files={"file": ("large.wav", large_data, "audio/wav")},
            data={"preprocess": "auto", "source": "web", "keep": "false"},
        )
        assert resp.status_code == 413

    @pytest.mark.asyncio
    async def test_503_asr_not_ready(self, app_no_asr):
        """503：ASR 引擎未就绪（asr=None）"""
        transport = ASGITransport(app=app_no_asr)
        client = AsyncClient(transport=transport, base_url="http://test")
        wav = _make_wav_bytes(duration=0.5)
        resp = await client.post(
            "/api/transcribe",
            files={"file": ("test.wav", wav, "audio/wav")},
            data={"preprocess": "auto", "source": "web", "keep": "false"},
        )
        assert resp.status_code == 503

    @pytest.mark.asyncio
    async def test_422_invalid_preprocess(self, app_no_asr):
        """422：preprocess 取值非法"""
        transport = ASGITransport(app=app_no_asr)
        client = AsyncClient(transport=transport, base_url="http://test")
        wav = _make_wav_bytes(duration=0.5)
        resp = await client.post(
            "/api/transcribe",
            files={"file": ("test.wav", wav, "audio/wav")},
            data={"preprocess": "invalid_level", "source": "web", "keep": "false"},
        )
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_422_invalid_source(self, app_no_asr):
        """422：source 取值非法"""
        transport = ASGITransport(app=app_no_asr)
        client = AsyncClient(transport=transport, base_url="http://test")
        wav = _make_wav_bytes(duration=0.5)
        resp = await client.post(
            "/api/transcribe",
            files={"file": ("test.wav", wav, "audio/wav")},
            data={"preprocess": "auto", "source": "invalid", "keep": "false"},
        )
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_422_invalid_keep(self, app_no_asr):
        """422：keep 取值非法"""
        transport = ASGITransport(app=app_no_asr)
        client = AsyncClient(transport=transport, base_url="http://test")
        wav = _make_wav_bytes(duration=0.5)
        resp = await client.post(
            "/api/transcribe",
            files={"file": ("test.wav", wav, "audio/wav")},
            data={"preprocess": "auto", "source": "web", "keep": "maybe"},
        )
        assert resp.status_code == 422


# ── 成功转写测试（需要 ASR 模型） ──

class TestTranscribeSuccess:
    """测试成功转写（需要 ASR 模型文件存在）"""

    @pytest.mark.skipif(
        not pytest.importorskip("sherpa_onnx", reason="sherpa-onnx 未安装"),
        reason="sherpa-onnx 不可用"
    )
    @pytest.mark.asyncio
    async def test_transcribe_wav_success(self, app_with_asr):
        """成功转写 WAV 文件，返回 {text, duration, segments, preprocess_applied}"""
        from web.server import _asr
        if _asr is None:
            pytest.skip("ASR 模型不可用")

        transport = ASGITransport(app=app_with_asr)
        client = AsyncClient(transport=transport, base_url="http://test")
        wav = _make_wav_bytes(duration=1.0)
        resp = await client.post(
            "/api/transcribe",
            files={"file": ("test.wav", wav, "audio/wav")},
            data={"preprocess": "auto", "source": "web", "keep": "false"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "text" in data
        assert "duration" in data
        assert "segments" in data
        assert "preprocess_applied" in data
        assert isinstance(data["text"], str)
        assert isinstance(data["duration"], (int, float))
        assert isinstance(data["segments"], list)
        assert data["preprocess_applied"] in ("none", "l0", "l0+enhanced")


# ── 任务 11：model 参数 + model_applied 回显 + VALID_PREPROCESS 收窄 ──

class TestTranscribeModelParam:
    """任务 11：model 参数校验（422）、model_applied 回显、preprocess 收窄（裁决 A）"""

    @pytest.mark.asyncio
    async def test_transcribe_model_enhanced_returns_model_applied(self, app_no_asr, monkeypatch):
        """model=enhanced → model_applied=enhanced"""
        # stub：替换 audio_processor 为假对象
        class FakeAP:
            def transcribe_bytes(self, raw, preprocess, source, keep,
                                 original_name, model="auto"):
                return {"text": "测试", "duration": 1.0, "segments": [],
                        "preprocess_applied": "l0+enhanced",
                        "model_applied": "enhanced"}
        from web import server as ws
        monkeypatch.setattr(ws, "_asr", FakeAP())
        # 现有测试无 client fixture（实际形态为 ASGITransport 手动构造），
        # 此处按实际形态调整：复用 _make_wav_bytes + 手动构造 client
        transport = ASGITransport(app=app_no_asr)
        client = AsyncClient(transport=transport, base_url="http://test")
        # 构造 multipart 请求上传 wav
        wav = _make_wav_bytes(0.5)
        resp = await client.post(
            "/api/transcribe",
            files={"file": ("t.wav", wav, "audio/wav")},
            data={"model": "enhanced", "preprocess": "auto"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["model_applied"] == "enhanced"
        assert body["preprocess_applied"] == "l0+enhanced"

    @pytest.mark.asyncio
    async def test_transcribe_invalid_model_returns_422(self, app_no_asr):
        transport = ASGITransport(app=app_no_asr)
        client = AsyncClient(transport=transport, base_url="http://test")
        wav = _make_wav_bytes(0.5)
        resp = await client.post(
            "/api/transcribe",
            files={"file": ("t.wav", wav, "audio/wav")},
            data={"model": "bogus"})
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_transcribe_three_model_tiers_ok(self, app_no_asr, monkeypatch):
        """I-3 回归：model=standard/auto/enhanced 三档调用均正常返回（FakeAP stub）"""
        class FakeAP:
            # 签名与真实 AudioProcessor.transcribe_bytes 一致（denoise 由内部处理，无需暴露）
            def transcribe_bytes(self, raw, preprocess, source, keep,
                                 original_name, model="auto"):
                return {"text": "测试", "duration": 1.0, "segments": [],
                        "preprocess_applied": "l0+enhanced" if model == "enhanced" else "l0",
                        "model_applied": "enhanced" if model == "enhanced" else "standard"}
        from web import server as ws
        monkeypatch.setattr(ws, "_asr", FakeAP())
        for model in ("standard", "auto", "enhanced"):
            transport = ASGITransport(app=app_no_asr)
            client = AsyncClient(transport=transport, base_url="http://test")
            wav = _make_wav_bytes(0.5)
            resp = await client.post(
                "/api/transcribe",
                files={"file": ("t.wav", wav, "audio/wav")},
                data={"model": model, "preprocess": "auto"})
            assert resp.status_code == 200, f"model={model} 应返回 200"
            body = resp.json()
            expected = "enhanced" if model == "enhanced" else "standard"
            assert body["model_applied"] == expected
            assert body["preprocess_applied"] == ("l0+enhanced" if model == "enhanced" else "l0")

    @pytest.mark.asyncio
    async def test_transcribe_invalid_preprocess_l0_returns_422(self, app_no_asr):
        """裁决 A：l0/l0l1 已废弃，422"""
        transport = ASGITransport(app=app_no_asr)
        client = AsyncClient(transport=transport, base_url="http://test")
        wav = _make_wav_bytes(0.5)
        resp = await client.post(
            "/api/transcribe",
            files={"file": ("t.wav", wav, "audio/wav")},
            data={"preprocess": "l0"})
        assert resp.status_code == 422

"""main.py 接线测试（评审 I-3.3）：_init_audio_processor 传递 denoise_enabled / snr_threshold 配置

参照 tests/test_listen_state.py 的 DummyListener 模式：
用 __new__ 绕过 WakeFlowListener.__init__（不加载任何模型/音频），
monkeypatch AudioProcessor / AudioRouter 构造，断言配置值正确传入。
"""
from main import WakeFlowListener


def _bare_listener(config):
    """构造绕过 __init__ 的 WakeFlowListener（不加载任何模型/音频）"""
    listener = WakeFlowListener.__new__(WakeFlowListener)
    listener.config = config
    return listener


def _install_fakes(monkeypatch):
    """把 AudioProcessor / AudioRouter 替换为记录构造参数的假类"""
    captured = {}

    class FakeAP:
        def __init__(self, **kwargs):
            captured["ap_kwargs"] = kwargs

    class FakeRouter:
        def __init__(self, **kwargs):
            captured["router_kwargs"] = kwargs

    monkeypatch.setattr("asr.processor.AudioProcessor", FakeAP)
    monkeypatch.setattr("asr.router.AudioRouter", FakeRouter)
    return captured


def test_init_audio_processor_passes_config_values(monkeypatch):
    """denoise_enabled / snr_threshold 从 config 传入 AudioProcessor / AudioRouter 构造"""
    captured = _install_fakes(monkeypatch)
    listener = _bare_listener({
        "sherpa": {
            "asr": {
                "model_dir": "models/paraformer-zh",
                "denoiser_model": None,
                "punctuation_model": None,
                "denoise_enabled": True,
            },
            "audio_router": {
                "default_model": "auto",
                "snr_threshold": 12.5,
                "snr_analysis_enabled": True,
            },
        },
    })
    listener._init_audio_processor()

    assert captured["ap_kwargs"]["denoise_enabled"] is True
    assert captured["ap_kwargs"]["router"] is listener._router
    assert captured["router_kwargs"]["snr_threshold"] == 12.5


def test_init_audio_processor_config_defaults(monkeypatch):
    """config 缺省时：denoise_enabled 默认 False、snr_threshold 默认 10.0"""
    captured = _install_fakes(monkeypatch)
    listener = _bare_listener({"sherpa": {}})
    listener._init_audio_processor()

    assert captured["ap_kwargs"]["denoise_enabled"] is False
    assert captured["router_kwargs"]["snr_threshold"] == 10.0

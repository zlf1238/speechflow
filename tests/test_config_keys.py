"""配置键回归：denoise_enabled 默认值与合并"""
from utils.config import DEFAULT_CONFIG, load_config


def test_default_denoise_enabled_false():
    assert DEFAULT_CONFIG["sherpa"]["asr"]["denoise_enabled"] is False


def test_load_config_has_denoise_enabled(repo_root):
    cfg = load_config(str(repo_root / "config.yaml"))
    assert "denoise_enabled" in cfg["sherpa"]["asr"]
    assert cfg["sherpa"]["asr"]["denoise_enabled"] is False


def test_load_config_override_denoise_enabled(tmp_path, repo_root):
    import shutil
    target = tmp_path / "cfg.yaml"
    shutil.copy(repo_root / "config.yaml", target)
    text = target.read_text(encoding="utf-8")
    # 注：config.yaml 已自带 denoise_enabled: false（实现后），
    # 直接在 punctuation_model 行后注入 true 会产生重复键（PyYAML 后者覆盖）；
    # 故改为替换唯一的 false 行，断言语义不变（显式 true 覆盖默认 false）。
    # 锚定到 sherpa.asr 段（带行首缩进），避免误替换其他段同名键。
    text = text.replace("\n    denoise_enabled: false", "\n    denoise_enabled: true")
    target.write_text(text, encoding="utf-8")
    cfg = load_config(str(target))
    assert cfg["sherpa"]["asr"]["denoise_enabled"] is True

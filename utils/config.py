"""配置加载模块：读取 config.yaml，合并默认值，校验必填字段"""

import copy
import logging
import os
from pathlib import Path
from typing import Any

import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent

DEFAULT_CONFIG: dict[str, Any] = {
    "audio": {
        "sample_rate": 16000,
        "bit_depth": 16,
        "channels": 1,
    },
    "buffer": {
        "pre_trigger_seconds": 3,
    },
    "sherpa": {
        "kws": {
            "model_dir": "models/kws-zipformer-zh-en",
            "keywords_file": "models/keywords.txt",
            # keywords_threshold / keywords_score 已固化为 WakeWordDetector 类常量，
            # 不再从 config.yaml 读取（技术设计 §5 配置精简）
        },
        "asr": {
            "streaming_model_dir": "models/asr-zipformer-zh-int8",
        },
        "endpoint": {
            "rule1_min_trailing_silence": 2.4,
            "rule2_min_trailing_silence": 1.2,
            "rule3_min_utterance_length": 300,
        },
    },
    "wake_word": {
        "models": [],
        "threshold": 0.7,
        "cooldown_seconds": 3,
    },

    "ipc": {
        "enabled": True,
        "port": 19530,
    },
    "logging": {
        "level": "info",
        "max_size_mb": 100,
        "keep_days": 30,
        "directory": "logs",
    },
}


def _resolve_relative_path(path: str) -> str:
    """把相对路径一律解析到项目根目录；绝对路径保持不变。"""
    p = Path(path)
    if p.is_absolute():
        return str(p)
    return str(ROOT_DIR / p)


def _resolve_config_paths(config: dict[str, Any]) -> dict[str, Any]:
    """将配置文件里的相对路径统一解析为基于项目根目录的路径。"""
    kws = config.get("sherpa", {}).get("kws", {})
    if kws.get("model_dir"):
        kws["model_dir"] = _resolve_relative_path(kws["model_dir"])
    if kws.get("keywords_file"):
        kws["keywords_file"] = _resolve_relative_path(kws["keywords_file"])

    asr_cfg = config.get("sherpa", {}).get("asr", {})
    if asr_cfg.get("streaming_model_dir"):
        asr_cfg["streaming_model_dir"] = _resolve_relative_path(asr_cfg["streaming_model_dir"])
    if asr_cfg.get("punctuation_model"):
        asr_cfg["punctuation_model"] = _resolve_relative_path(asr_cfg["punctuation_model"])

    log_cfg = config.get("logging", {})
    if log_cfg.get("directory"):
        log_cfg["directory"] = _resolve_relative_path(log_cfg["directory"])

    return config


def load_config(path: str = "config.yaml") -> dict[str, Any]:
    """加载 YAML 配置文件，缺失字段使用默认值

    参数:
        path: 配置文件路径

    返回:
        合并后的配置字典

    异常:
        FileNotFoundError: 配置文件不存在
    """
    if not os.path.exists(path):
        # 允许从任意工作目录加载项目根目录下的 config.yaml
        root_path = ROOT_DIR / path
        if root_path.exists():
            path = str(root_path)

    if not os.path.exists(path):
        raise FileNotFoundError(f"配置文件不存在: {path}")

    with open(path, "r", encoding="utf-8") as f:
        user_config = yaml.safe_load(f) or {}

    # 递归合并默认值（深拷贝，避免后续路径解析污染 DEFAULT_CONFIG）
    config = _deep_merge(copy.deepcopy(DEFAULT_CONFIG), user_config)

    # 相对路径统一基于项目根目录解析，Windows/WSL 工作目录不同也不影响
    config = _resolve_config_paths(config)

    # 校验必填字段
    _validate_config(config)

    return config


def _deep_merge(base: dict, override: dict) -> dict:
    """递归合并两个字典"""
    for key, value in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            base[key] = _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def _validate_config(config: dict[str, Any]) -> None:
    """校验配置必填字段"""
    logger = logging.getLogger("wakeflow.config")

    # sherpa-onnx KWS 使用 keywords.txt 配置唤醒词，model_dir/keywords_file 为必填
    kws = config.get("sherpa", {}).get("kws", {})
    if not kws.get("model_dir"):
        logger.warning("sherpa.kws.model_dir 未配置，唤醒词检测将无法启动")


def save_config(path: str, config: dict) -> None:
    """保存配置到 YAML 文件

    参数:
        path: 配置文件路径
        config: 配置字典
    """
    # newline="\n"：无论 Windows/WSL 都写出 LF，避免同一文件被两边来回改成 CRLF/LF
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        yaml.dump(config, f, allow_unicode=True, default_flow_style=False)
    logger = logging.getLogger("wakeflow.config")
    logger.info("配置已保存: %s", path)

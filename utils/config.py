"""配置加载模块：读取 config.yaml，合并默认值，校验必填字段"""

import copy
import logging
import os
from pathlib import Path
from typing import Any

import yaml

from utils.paths import PROJECT_ROOT as ROOT_DIR

DEFAULT_CONFIG: dict[str, Any] = {
    "audio": {
        "sample_rate": 16000,
        "bit_depth": 16,
        "channels": 1,
        # 麦克风设备索引（None=自动探测）。由设置页 microphone（设备名）解析写入，
        # 同时也是 AudioCapture 的 device 参数来源。
        "device": None,
        # /api/transcribe 未显式传 keep 时的默认保存行为（对应设置页 autosave 开关）
        "autosave_default": False,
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
            # 目标架构键（与 config.yaml 对齐，见技术设计 §5）：
            # 引擎已迁移为 AudioProcessor（asr/processor.py），读取键为 model_dir；
            # streaming_model_dir（Zipformer 流式引擎专用）已随 engine.py 删除。
            "model_dir": "models/paraformer-zh",
            "denoiser_model": "models/denoiser-gtcrn/model.onnx",
            "vad_model": "models/vad/silero_vad.onnx",
            "punctuation_model": "models/punct-zh/model.onnx",
            # 2026-08：GTCRN 降噪默认关闭（消融实测干净场景有害 +0.034）；
            # standard/auto 链路按此开关，enhanced 链路强制降噪不受影响。
            "denoise_enabled": False,
        },
        "audio_router": {
            # REQ-2.9 路由配置：default_model=auto/standard/enhanced；
            # snr_threshold 低于则 auto 模式启用 GTCRN 降噪（不再走增强级）。
            "default_model": "auto",
            "snr_threshold": 10,
            "snr_analysis_enabled": True,
        },
    },
    "wake_word": {
        "models": [],
        # KWS 检测阈值：与 WakeWordDetector.DEFAULT_THRESHOLD 一致；
        # 设置页 sensitivity（1-10）映射写入，main.py 构造检测器时读取。
        "threshold": 0.25,
        "cooldown_seconds": 3,
        # 目标架构键（与 config.yaml 对齐）：main.py 已配置化读取本键
        # （_max_listening_seconds / _silence_fallback_seconds，任务 8），
        # 代码常量仅作兜底默认值；MAX_LISTENING_SECONDS 已按目标收紧为 15.0。
        "silence_fallback_seconds": 2.0,
        "max_listening_seconds": 15.0,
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
    # 新增模型路径键（denoiser_model/vad_model/punctuation_model）统一解析为
    # 项目根目录绝对路径：processor.py 内部亦自行解析，vad_model 消费方
    # （vad.create_vad）直接透传 sherpa-onnx，必须依赖此处解析。
    for key in ("denoiser_model", "vad_model", "punctuation_model"):
        if asr_cfg.get(key):
            asr_cfg[key] = _resolve_relative_path(asr_cfg[key])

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


# 设置页（POST /api/config）允许更新/保存的顶层键白名单：
#   - 功能键（audio/buffer/sherpa/wake_word/ipc/logging）：deep-merge 进当前配置，
#     防止整体替换丢失运行时键（曾导致唤醒链路 KeyError 静默失效）；
#   - UI 展示键（language/sensitivity/autosave/microphone）：透传存储，
#     由 web/server.py update_config 做功能接线（sensitivity→阈值、microphone→设备等）。
CONFIG_UPDATE_ALLOWED_KEYS = {
    "audio", "buffer", "sherpa", "wake_word", "ipc", "logging",
    "language", "sensitivity", "autosave", "microphone",
}


def merge_config_update(current: dict, update: dict) -> dict:
    """把设置页提交的字段 deep-merge 进当前配置，返回合并后的新配置

    - 仅接受白名单内顶层键，未知键忽略并告警（防任意环境污染）
    - 已知 dict 键递归合并，绝不整体替换
    - 不修改入参（deepcopy 后合并）
    """
    merged = copy.deepcopy(current)
    for key, value in update.items():
        if key not in CONFIG_UPDATE_ALLOWED_KEYS:
            logging.getLogger("wakeflow.config").warning(
                "配置更新忽略未知键: %s", key
            )
            continue
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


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

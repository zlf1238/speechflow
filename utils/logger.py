"""日志管理模块：按文件大小轮转，自动切割"""

import logging
import os
from logging.handlers import RotatingFileHandler
from typing import Any


def setup_logger(config: dict[str, Any]) -> logging.Logger:
    """配置全局日志器（配置在根日志器上，所有模块自动继承）

    参数:
        config: 配置字典（包含 logging 字段）

    返回:
        根日志器实例
    """
    log_config = config["logging"]
    log_level = log_config["level"].upper()
    log_dir = log_config["directory"]
    max_bytes = log_config["max_size_mb"] * 1024 * 1024
    keep_days = log_config["keep_days"]
    backup_count = max(keep_days * 24, 1)

    # 确保日志目录存在
    os.makedirs(log_dir, exist_ok=True)

    # 配置根日志器，所有子模块自动继承
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, log_level, logging.INFO))

    # 清除已有 handler，防止重复
    root_logger.handlers.clear()

    # 文件处理器（按大小轮转）
    file_handler = RotatingFileHandler(
        filename=os.path.join(log_dir, "wakeflow.log"),
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
    file_handler.setLevel(log_level)
    file_handler.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s:%(lineno)d - %(message)s"
    ))

    # 控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(log_level)
    console_handler.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    ))

    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)

    return root_logger

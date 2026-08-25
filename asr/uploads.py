"""uploads/ 落盘与清理模块：转写前的原始文件保存 + 过期目录清理

从 asr/engine.py 提取（目标架构：engine.py 将整体删除，uploads 逻辑独立成模块）。
对外接口：
  - save_upload(raw, source, original_name) -> Optional[str]
  - init_uploads_cleanup() -> None
"""

import logging
import re
import shutil
import threading
import unicodedata
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

from utils.paths import PROJECT_ROOT as ROOT_DIR

logger = logging.getLogger("asr.uploads")

# uploads/ 清理相关常量
UPLOADS_DIR = str(ROOT_DIR / "uploads")
UPLOADS_RETENTION_DAYS = 30


def _cleanup_uploads_once():
    """一次性扫描 uploads/ 目录，删除超过 30 天的日期子目录

    由程序启动时调用，以及每日定时器递归调用。
    """
    uploads_root = Path(UPLOADS_DIR)
    if not uploads_root.exists():
        return

    cutoff = datetime.now() - timedelta(days=UPLOADS_RETENTION_DAYS)
    cutoff_str = cutoff.strftime("%Y-%m-%d")

    for date_dir in uploads_root.iterdir():
        if not date_dir.is_dir():
            continue
        # 日期目录名格式：yyyy-mm-dd
        dir_name = date_dir.name
        if len(dir_name) != 10 or dir_name < cutoff_str:
            try:
                shutil.rmtree(date_dir)
                logger.info("清理过期 uploads 目录: %s", date_dir)
            except Exception as e:
                logger.warning("清理 uploads 目录失败: %s (%s)", date_dir, e)


def _start_daily_cleanup_timer():
    """启动每日定时清理 timer（递归注册，每日固定时刻扫描）"""
    # 计算到下一个凌晨 3:00 的时间间隔
    now = datetime.now()
    next_run = now.replace(hour=3, minute=0, second=0, microsecond=0)
    if next_run <= now:
        next_run += timedelta(days=1)
    interval = (next_run - now).total_seconds()

    def _timer_task():
        try:
            _cleanup_uploads_once()
        except Exception as e:
            logger.warning("uploads 清理任务异常（不影响下次注册）: %s", e)
        finally:
            # 递归注册下一次——确保清理异常也不会使定时器链断裂
            try:
                _start_daily_cleanup_timer()
            except Exception as e:
                logger.error("重新注册清理定时器失败，清理链终止: %s", e)

    timer = threading.Timer(interval, _timer_task)
    timer.daemon = True
    timer.start()
    logger.info("uploads 清理定时器已注册，下次执行: %s (%.0f 秒后)", next_run, interval)


def save_upload(raw: bytes, source: str, original_name: str) -> Optional[str]:
    """将转写前的原始文件保存到 uploads/ 目录

    落盘路径：uploads/<yyyy-mm-dd>/<source>_<timestamp>_<原文件名>
    保存失败仅打 warning，不阻塞转写结果返回。

    参数:
        raw: 原始文件字节流
        source: 调用方标识（web/service）
        original_name: 原始文件名

    返回:
        保存成功的文件路径字符串；失败返回 None
    """
    try:
        date_str = datetime.now().strftime("%Y-%m-%d")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dest_dir = Path(UPLOADS_DIR) / date_str
        dest_dir.mkdir(parents=True, exist_ok=True)

        # 构造安全文件名：NFKC 规范化 + 剥离路径分量（防目录穿越）+ 过滤控制字符
        safe_name = unicodedata.normalize("NFKC", Path(original_name).name or "")
        safe_name = re.sub(r"[\x00-\x1f\x7f/\\]", "_", safe_name).strip().strip(".")
        if not safe_name:
            safe_name = "unnamed"
        dest_name = f"{source}_{timestamp}_{safe_name}"
        dest_path = dest_dir / dest_name

        dest_path.write_bytes(raw)
        logger.info("原始文件已保存: %s", dest_path)
        return str(dest_path)
    except Exception as e:
        logger.warning("保存 uploads 文件失败: %s", e)
        return None


def init_uploads_cleanup():
    """初始化 uploads/ 清理任务：启动期一次性扫描 + 每日定时扫描"""
    # 确保 uploads/ 目录存在
    Path(UPLOADS_DIR).mkdir(parents=True, exist_ok=True)

    # 启动期一次性扫描
    _cleanup_uploads_once()

    # 启动每日定时器
    _start_daily_cleanup_timer()

    logger.info("uploads/ 清理任务已启动（保留 %d 天）", UPLOADS_RETENTION_DAYS)

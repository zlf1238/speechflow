"""预处理策略路由 AudioRouter

根据来源(mic/file)与 model 参数(auto/standard/enhanced)决定是否启用增强链路。
ROUTER 只做决策，不处理音频。
"""
import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np

from asr.preprocess import estimate_snr_db

logger = logging.getLogger("asr.router")

VALID_MODELS = {"auto", "standard", "enhanced"}


@dataclass
class RoutingResult:
    """路由决策结果"""
    chain: str          # "realtime" | "standard" | "enhanced"
    enhanced: bool      # 是否启用增强级（BPF+MEDFILT）
    model_applied: str  # "standard" | "enhanced"（回显用）
    denoise: Optional[bool] = None  # 2026-08：None=按 AP 配置默认；True=强制 GTCRN（auto 低 SNR）


class AudioRouter:
    def __init__(self, default_model: str = "auto",
                 snr_threshold: float = 15.0,
                 snr_analysis_enabled: bool = True):
        # default_model 首位（技术设计 §3.8.1）
        if default_model not in VALID_MODELS:
            logger.warning("default_model 非法 %r，回退 auto", default_model)
            default_model = "auto"
        self._default_model = default_model
        self._snr_threshold = snr_threshold
        self._snr_analysis_enabled = snr_analysis_enabled

    def route(self, source: str, model: str = "auto",
              pcm: Optional[np.ndarray] = None) -> RoutingResult:
        if source == "mic":
            return RoutingResult(chain="realtime", enhanced=False,
                                 model_applied="standard", denoise=None)
        # source == "file"
        if model not in VALID_MODELS:
            logger.warning("model 参数非法 %r，回退 default_model=%s",
                           model, self._default_model)
            model = self._default_model  # 回退 default_model（技术设计 §3.8.3）
        if model == "standard":
            return RoutingResult(chain="standard", enhanced=False,
                                 model_applied="standard", denoise=None)
        if model == "enhanced":
            return RoutingResult(chain="enhanced", enhanced=True,
                                 model_applied="enhanced", denoise=None)
        # auto：SNR 分析（输入为解码后原始 PCM）
        if not self._snr_analysis_enabled or pcm is None or len(pcm) == 0:
            logger.warning("SNR 分析不可用，回退标准链路")
            return RoutingResult(chain="standard", enhanced=False,
                                 model_applied="standard", denoise=None)
        try:
            snr_db = estimate_snr_db(pcm, 16000)
        except Exception as e:
            logger.warning("SNR 分析失败，回退标准链路: %s", e)
            return RoutingResult(chain="standard", enhanced=False,
                                 model_applied="standard", denoise=None)
        if snr_db < self._snr_threshold:
            # 2026-08：低 SNR → 只启用 GTCRN 降噪（实测增强级在噪声场景大幅有害），
            # 不再走增强链路（BPF+MEDFILT 仅 model=enhanced 手动启用）
            return RoutingResult(chain="standard", enhanced=False,
                                 model_applied="standard", denoise=True)
        return RoutingResult(chain="standard", enhanced=False,
                             model_applied="standard", denoise=None)

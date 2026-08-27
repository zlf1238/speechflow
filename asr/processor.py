"""统一音频处理器 AudioProcessor

目标架构核心组件：实时与文件两条路径最终都汇聚到 transcribe()。
内部流水线：标准化 → 降噪 → [增强级] → Paraformer 非流式识别 → 标点恢复。
本文件为逐步实现版——当前实现标准化 + Paraformer + 标点（降噪/增强后续任务接入）。
"""
import logging
import threading
from pathlib import Path
from typing import Optional

import numpy as np

from asr.exceptions import DecodeError
from utils.paths import PROJECT_ROOT as ROOT_DIR

logger = logging.getLogger("asr.processor")

DEFAULT_PUNCT_MODEL = str(ROOT_DIR / "models" / "punct-zh" / "model.onnx")


def _resample(pcm: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """简单线性插值重采样"""
    if orig_sr == target_sr:
        return pcm
    ratio = target_sr / orig_sr
    target_len = int(len(pcm) * ratio)
    indices = np.linspace(0, len(pcm) - 1, target_len)
    return np.interp(indices, np.arange(len(pcm)), pcm.astype(np.float64)).astype(pcm.dtype)


def _decode_audio(raw: bytes) -> tuple[np.ndarray, int]:
    """解码音频字节流为 PCM（miniaudio 优先，soundfile 回退）"""
    try:
        import miniaudio
        result = miniaudio.decode(
            raw, sample_rate=16000, nchannels=1,
            output_format=miniaudio.SampleFormat.SIGNED16)
        pcm = np.array(result.samples, dtype=np.int16)
        if len(pcm) == 0:
            raise DecodeError("解码结果为空（音频可能损坏）")
        return pcm, result.sample_rate
    except ImportError:
        import soundfile as sf
        import io
        # libsndfile 按文件实际采样率读出（可能非 16k，如 44.1k/48k），
        # 与 miniaudio 分支保持一致：统一重采样到 16kHz（_resample 线性插值）。
        pcm, sr = sf.read(io.BytesIO(raw), dtype="int16")
        if sr != 16000:
            pcm = _resample(pcm, sr, 16000)
            sr = 16000
        return pcm, sr
    except DecodeError:
        raise
    except Exception as e:
        raise DecodeError(f"音频解码失败: {e}")


def _normalize_pcm(pcm: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
    """输入标准化：下混单声道 → 重采样 16kHz → float32 [-1,1]"""
    if pcm.ndim > 1:
        pcm = pcm.mean(axis=1)
    if sr != 16000:
        pcm = _resample(pcm, sr, 16000)
        sr = 16000
    if pcm.dtype == np.int16:
        pcm = pcm.astype(np.float32) / 32768.0
    elif pcm.dtype != np.float32:
        pcm = pcm.astype(np.float32)
    if pcm.dtype == np.float32 and pcm.size and (abs(pcm.max()) > 1.0 or abs(pcm.min()) > 1.0):
        peak = max(abs(pcm.max()), abs(pcm.min()))
        pcm = pcm / peak
    return pcm, sr


class AudioProcessor:
    """统一音频处理器：标准化 → 降噪 → [增强] → ASR → 标点"""

    def __init__(self, model_dir: str, denoiser_model: Optional[str] = None,
                 punct_model_path: Optional[str] = None,
                 router: Optional = None,
                 denoise_enabled: bool = False):
        self._model_dir = model_dir
        self._router = router  # 本任务仅存储；任务 11 transcribe_bytes 用它决策 enhanced
        self._denoise_enabled = denoise_enabled  # 2026-08：GTCRN 降噪默认关闭
        # 降噪初始化失败一律降级为 None（transcribe 跳过降噪，不崩溃）
        try:
            self._denoiser = self._create_denoiser(denoiser_model)
        except Exception as e:
            logger.warning("降噪初始化失败，降噪跳过: %s", e)
            self._denoiser = None
        self._recognizer = self._create_recognizer()
        self._punct = self._create_punct(punct_model_path)
        self._transcribe_lock = threading.Lock()

    def _create_recognizer(self):
        import sherpa_onnx
        model_dir = self._resolve_model_dir()
        # 1.13.4 实证：from_paraformer 的 paraformer 参数接受模型文件路径（非 Config 对象）
        model_file = model_dir / "model.int8.onnx"
        if not model_file.exists():
            model_file = model_dir / "model.onnx"
        return sherpa_onnx.OfflineRecognizer.from_paraformer(
            paraformer=str(model_file),
            tokens=str(model_dir / "tokens.txt"),
            num_threads=1,
            sample_rate=16000,
            feature_dim=80,
            decoding_method="greedy_search",
            provider="cpu",
        )

    def _resolve_model_dir(self):
        from pathlib import Path
        d = Path(getattr(self, "_model_dir", "models/paraformer-zh"))
        if not d.is_absolute():
            d = ROOT_DIR / d
        return d

    def _create_punct(self, punct_model_path: Optional[str]):
        try:
            import sherpa_onnx
            path = Path(punct_model_path or DEFAULT_PUNCT_MODEL)
            if not path.is_absolute():
                path = ROOT_DIR / path
            if not path.exists():
                logger.warning("标点模型不存在（%s），输出不含标点", path)
                return None
            return sherpa_onnx.OfflinePunctuation(
                sherpa_onnx.OfflinePunctuationConfig(
                    model=sherpa_onnx.OfflinePunctuationModelConfig(
                        ct_transformer=str(path), num_threads=1)))
        except Exception as e:
            logger.warning("标点模型加载失败，降级为无标点: %s", e)
            return None

    def _create_denoiser(self, denoiser_model: Optional[str]):
        """加载 OfflineSpeechDenoiser（GTCRN）；失败降级为 None"""
        if not denoiser_model:
            return None
        path = Path(denoiser_model)
        if not path.is_absolute():
            path = ROOT_DIR / path
        if not path.exists():
            logger.warning("降噪模型不存在（%s），降噪跳过", path)
            return None
        try:
            import sherpa_onnx
            return sherpa_onnx.OfflineSpeechDenoiser(
                sherpa_onnx.OfflineSpeechDenoiserConfig(
                    model=sherpa_onnx.OfflineSpeechDenoiserModelConfig(
                        # 控制器裁决 A（1.13.4 实证）：OfflineSpeechDenoiserModelConfig 无 model 参数，
                        # 模型路径在 gtcrn 子配置中
                        gtcrn=sherpa_onnx.OfflineSpeechDenoiserGtcrnModelConfig(
                            model=str(path)),
                        num_threads=1,
                        provider="cpu")))
        except Exception as e:
            logger.warning("降噪模型加载失败，降噪跳过: %s", e)
            return None

    def _import_enhanced(self):
        """延迟导入增强级（scipy 缺失时返回 None，调用方降级）"""
        try:
            from asr.preprocess import enhanced_preprocess
            return enhanced_preprocess
        except ImportError:
            logger.warning("scipy 不可用，增强级降级跳过")
            return None

    def add_punctuation(self, text: str) -> str:
        if not text or self._punct is None:
            return text
        try:
            return self._punct.add_punctuation(text)
        except Exception as e:
            logger.warning("标点恢复失败，返回原文: %s", e)
            return text

    def transcribe(self, pcm: np.ndarray, sr: int, enhanced: bool = False,
                   normalize: bool = True, denoise: Optional[bool] = None) -> dict:
        """统一识别入口（本阶段实现标准化+ASR+标点，降噪/增强后续接入）

        denoise 三态（2026-08）：
          - enhanced=True 时强制降噪（增强链路契约含 GTCRN）；
          - 否则 denoise 显式传值优先；
          - 否则按 __init__ 的 denoise_enabled 配置默认（默认 False = l0 直识）。
        """
        duration = len(pcm) / sr if sr else 0.0
        # ① 标准化
        preprocess_applied = "none"
        if normalize:
            pcm, sr = _normalize_pcm(pcm, sr)
            preprocess_applied = "l0"
        # ② 降噪（denoise 决策：enhanced 强制 > 显式参数 > 配置默认；
        # normalize=False 时 pcm 为调用方原始输入，不满足 run 契约，降噪跳过）
        use_denoise = True if enhanced else (self._denoise_enabled if denoise is None else denoise)
        if self._denoiser is not None and normalize and use_denoise:
            try:
                denoised = self._denoiser.run(pcm, 16000)  # run(samples, sample_rate) -> DenoisedAudio
                # 1.13.4 实证：DenoisedAudio.samples 为 list——转 ndarray，保证后续步骤契约
                pcm = np.asarray(denoised.samples, dtype=np.float32)
            except Exception as e:
                logger.warning("降噪跳过: %s", e)
        # ③ 增强级（仅 enhanced=True；输入须为标准化后 16kHz 单声道）
        if enhanced:
            enh = self._import_enhanced()
            if enh is not None:
                try:
                    pcm = enh(pcm, 16000)
                    preprocess_applied = "l0+enhanced"
                except Exception as e:
                    logger.warning("增强级执行失败，降级为 l0: %s", e)
            # enh 为 None（scipy 缺失）时保持 preprocess_applied 不变
        # ④ Paraformer 非流式识别
        text = self._recognize(pcm)
        # ⑤ 标点恢复
        text = self.add_punctuation(text)
        return {
            "text": text,
            "duration": duration,
            "segments": [],
            "preprocess_applied": preprocess_applied,
        }

    def _recognize(self, pcm) -> str:
        # 防御：list（如 DenoisedAudio.samples，1.13.4 实测为 list）→ ndarray
        pcm = np.asarray(pcm)
        stream = self._recognizer.create_stream()
        # int16 输入必须归一（否则量级错 32768×，识别全乱）；float32 原样直传
        samples = (pcm.astype(np.float32) / 32768.0
                   if pcm.dtype == np.int16 else pcm.astype(np.float32))
        stream.accept_waveform(16000, samples)
        self._recognizer.decode_stream(stream)
        # 1.13.4 实证：结果在 OfflineStream.result（无 get_result 方法，装模型后实测暴露）
        result = stream.result
        text = result.text if hasattr(result, "text") else str(result)
        return text.strip()

    def transcribe_bytes(self, raw: bytes, preprocess: str = "auto",
                         source: str = "web", keep: bool = False,
                         original_name: str = "unknown",
                         model: str = "auto") -> dict:
        with self._transcribe_lock:
            pcm, sr = _decode_audio(raw)
            if self._router is not None:
                r = self._router.route(source="file", model=model, pcm=pcm)
                enhanced, model_applied, denoise = r.enhanced, r.model_applied, r.denoise
            else:
                # 无 ROUTER 时回退直判（与任务 2 相同）
                enhanced = (model == "enhanced")
                model_applied = "enhanced" if enhanced else "standard"
                denoise = None
            # §3.8.2 互斥防御：preprocess=none（跳过标准化）与 model=enhanced 互斥——
            # 增强级输入须为标准化后 16kHz float32 单声道；直调 transcribe_bytes 绕过
            # web 校验时在此兜底降级为 standard（normalize=False 输入不满足增强级契约）
            if enhanced and preprocess == "none":
                logger.warning("preprocess=none 与 model=enhanced 互斥，增强级降级为 standard")
                enhanced = False
                model_applied = "standard"
            result = self.transcribe(pcm, sr, enhanced=enhanced,
                                     normalize=(preprocess != "none"),
                                     denoise=denoise)
            result["model_applied"] = model_applied
            if keep:
                from asr.uploads import save_upload
                save_upload(raw, source, original_name)
            return result

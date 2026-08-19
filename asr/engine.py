"""ASR 核心引擎：加载 sherpa-onnx OnlineRecognizer，实现文件转写与实时转写基础设施

架构要点：
  - 全程序唯一实例，一份模型多场景共用
  - 持有串行锁（threading.Lock），同一时刻只允许一个 transcribe 任务
  - miniaudio 解码 MP3/WAV → PCM
  - 预处理层调度（L0/L1，委托 asr/preprocess.py）
  - uploads/ 落盘与清理任务
"""

import json
import logging
import os
import re
import shutil
import threading
import time
import unicodedata
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np

from asr.exceptions import DecodeError
from utils.paths import PROJECT_ROOT as ROOT_DIR

logger = logging.getLogger("asr.engine")

# 转写文本日志脱敏：默认不打印全文（仅长度）。
# 排查问题时设环境变量 SPEECHFLOW_LOG_TEXT=1 打印前 50 字。
_LOG_TRANSCRIPTION_TEXT = os.environ.get("SPEECHFLOW_LOG_TEXT", "0") == "1"

# uploads/ 清理相关常量
UPLOADS_DIR = str(ROOT_DIR / "uploads")
UPLOADS_RETENTION_DAYS = 30

# 热词相关路径：从唤醒词权威状态文件动态生成，提升同音词命中（如 小新 vs 小心）
WAKEWORDS_STATE_FILE = str(ROOT_DIR / "models" / "wakewords_state.json")
KEYWORDS_FILE = str(ROOT_DIR / "models" / "keywords.txt")
HOTWORDS_FILE = str(ROOT_DIR / "models" / "hotwords.txt")


def _build_hotwords_file() -> Optional[str]:
    """从唤醒词权威状态文件生成热词文件（每行一个词，去除标点空白）

    热词用于同音字纠错：如唤醒词「你好，小新」→ 热词「你好小新」，
    识别时该路径获得偏置，避免被听成「你好小心」。
    状态文件缺失或无可激活词时回退 keywords.txt；仍为空返回 None（不启用热词）。

    返回:
        热词文件路径；无热词时返回 None
    """
    words: list[str] = []
    if os.path.exists(WAKEWORDS_STATE_FILE):
        try:
            with open(WAKEWORDS_STATE_FILE, "r", encoding="utf-8") as f:
                items = json.load(f)
            words = [it.get("name", "") for it in items if it.get("active")]
        except Exception as e:
            logger.warning("读取唤醒词状态文件失败（回退 keywords.txt）: %s", e)
    if not words and os.path.exists(KEYWORDS_FILE):
        with open(KEYWORDS_FILE, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                words.append(line.split("@", 1)[1].strip() if "@" in line else line)
    # 去除标点与空白，仅保留有效词（含中文与字母数字）
    cleaned: list[str] = []
    for w in words:
        c = re.sub(r"[\s，。！？、,.!?;；:：'\"“”‘’《》<>()（）【】\-]", "", w)
        if c and c not in cleaned:
            cleaned.append(c)
    if not cleaned:
        logger.info("无可用热词，跳过热词加权")
        return None
    out = Path(HOTWORDS_FILE)
    out.parent.mkdir(parents=True, exist_ok=True)
    # newline="\n"：Windows/WSL 统一写 LF，避免热词文件行尾被来回改写
    out.write_text("\n".join(cleaned) + "\n", encoding="utf-8", newline="\n")
    logger.info("热词文件已生成: %s（%d 词）: %s", out, len(cleaned), cleaned)
    return str(out)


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


class ASREngine:
    """ASR 核心引擎

    全程序唯一实例，加载 sherpa-onnx OnlineRecognizer（流式识别器），
    持有 miniaudio 解码与串行锁。
    """

    # 标点恢复模型默认路径（可在构造时通过 punct_model_path 覆盖）
    # sherpa-onnx 自带 CT-Transformer 中英标点模型，缺失时自动降级为无标点输出
    DEFAULT_PUNCT_MODEL = str(ROOT_DIR / "models" / "punct-zh" / "model.onnx")

    def __init__(self, model_dir: str, endpoint_config: dict, punct_model_path: Optional[str] = None, hotwords_score: float = 2.0):
        """初始化 ASR 引擎

        参数:
            model_dir: ASR 模型目录路径（如 models/asr-zipformer-zh-int8）
            endpoint_config: 端点检测参数字典，含 rule1/rule2/rule3
            punct_model_path: 标点恢复模型 onnx 路径；默认 models/punct-zh/model.onnx，
                文件不存在或加载失败时降级为无标点输出（不阻断识别）。
            hotwords_score: 热词偏置分数，用于同音字纠错（如 小新 vs 小心）。
                热词自动取 active 唤醒词去标点生成；0 或 None 表示不启用。

        异常:
            RuntimeError: ASR 模型加载失败
        """
        import sherpa_onnx

        model_dir = Path(model_dir)
        if not model_dir.is_absolute():
            model_dir = ROOT_DIR / model_dir

        # 模型文件路径——fp32 优先（与 KWS detector.py 策略一致）
        # 当前仅下载了 int8 版，如需 fp32 需另行下载
        encoder_int8 = model_dir / "encoder.int8.onnx"
        encoder_fp32 = model_dir / "encoder.onnx"
        joiner_int8 = model_dir / "joiner.int8.onnx"
        joiner_fp32 = model_dir / "joiner.onnx"

        self._encoder = str(encoder_fp32 if encoder_fp32.exists() else encoder_int8)
        self._decoder = str(model_dir / "decoder.onnx")
        self._joiner = str(joiner_fp32 if joiner_fp32.exists() else joiner_int8)
        self._tokens = str(model_dir / "tokens.txt")

        # 验证模型文件
        for p in [self._encoder, self._decoder, self._joiner, self._tokens]:
            if not Path(p).exists():
                raise RuntimeError(f"ASR 模型文件不存在: {p}")

        # 保存构造期参数，供热词热更新（reload_hotwords）重建 recognizer 使用
        self._endpoint_config = dict(endpoint_config or {})
        self._hotwords_score = float(hotwords_score or 0)

        # recognizer 原子替换锁 + 活跃 stream 注册表（stream → 创建它的 recognizer 快照）。
        # 热词热更新仅在无活跃 stream 时替换 recognizer，杜绝旧 stream 与新 recognizer 错配。
        self._recognizer_lock = threading.Lock()
        self._stream_recognizers: dict = {}

        # 串行锁：同一时刻只允许一个转写任务（FastAPI 线程池与主循环线程分离，不阻塞 KWS）。
        # 实例级锁（替代历史版本模块级全局锁）：保持单实例串行语义，同时避免多实例/测试互相阻塞。
        self._transcribe_lock = threading.Lock()

        # 构造 OnlineRecognizer
        # sherpa-onnx >= 1.10 使用 from_transducer 类方法（不再接受 __init__ 直接传参）
        # 热词：由唤醒词状态自动生成，提升同音词命中（小新/小心）；增删唤醒词后可通过
        # reload_hotwords() 热更新（不再依赖重启）
        # 注意：sherpa-onnx 要求热词必须搭配 modified_beam_search，无热词时保持 greedy_search 原行为
        hotwords_file = _build_hotwords_file()
        self._recognizer = self._create_recognizer(hotwords_file, self._hotwords_score)

        # ── 标点恢复模型（缺失/失败自动降级，不阻断 ASR）──
        self._punct: Optional[Any] = None
        try:
            punct_path = Path(punct_model_path or self.DEFAULT_PUNCT_MODEL)
            if not punct_path.is_absolute():
                punct_path = ROOT_DIR / punct_path
            if punct_path.exists():
                self._punct = sherpa_onnx.OfflinePunctuation(
                    sherpa_onnx.OfflinePunctuationConfig(
                        model=sherpa_onnx.OfflinePunctuationModelConfig(
                            ct_transformer=str(punct_path),
                            num_threads=1,
                        )
                    )
                )
                logger.info("标点恢复模型已加载: %s", punct_path)
            else:
                logger.warning(
                    "标点恢复模型不存在（%s），输出将不含标点（仅告警不阻断）", punct_path
                )
        except Exception as e:
            logger.warning("标点恢复模型加载失败，降级为无标点输出: %s", e)
            self._punct = None

        logger.info("ASR 引擎初始化完成 (模型: %s)", model_dir)

    def _create_recognizer(self, hotwords_file: Optional[str], hotwords_score: float):
        """构造 OnlineRecognizer（sherpa-onnx 热词在构造时读取文件，不支持热更新）

        热词热更新（reload_hotwords）通过重建 recognizer 实现；本方法同时被
        __init__ 与 reload_hotwords 使用，保证两份路径构造参数一致。
        """
        import sherpa_onnx

        decoding_method = "modified_beam_search" if hotwords_file else "greedy_search"
        try:
            return sherpa_onnx.OnlineRecognizer.from_transducer(
                tokens=self._tokens,
                encoder=self._encoder,
                decoder=self._decoder,
                joiner=self._joiner,
                num_threads=1,
                sample_rate=16000,
                feature_dim=80,
                enable_endpoint_detection=True,
                rule1_min_trailing_silence=self._endpoint_config.get(
                    "rule1_min_trailing_silence", 2.4
                ),
                rule2_min_trailing_silence=self._endpoint_config.get(
                    "rule2_min_trailing_silence", 1.2
                ),
                rule3_min_utterance_length=self._endpoint_config.get(
                    "rule3_min_utterance_length", 300
                ),
                provider="cpu",
                decoding_method=decoding_method,
                hotwords_file=hotwords_file,
                hotwords_score=hotwords_score,
            )
        except Exception as e:
            raise RuntimeError(f"OnlineRecognizer 创建失败: {e}")

    def reload_hotwords(self) -> bool:
        """热词热更新：重建热词文件并原子替换 recognizer

        安全约束：
          - 仅在没有活跃 stream（实时聆听或文件转写进行中）时替换，避免旧 stream
            与新 recognizer 错配。返回 False 表示存在活跃 stream，调用方应稍后重试；
          - 构建新 recognizer 耗时（秒级 ONNX 图构建），在锁外执行；锁内仅原子替换
            引用，并在构建期间若出现新活跃 stream 则放弃替换（保持旧 recognizer）。
        """
        with self._recognizer_lock:
            if self._stream_recognizers:
                return False
            hotwords_file = _build_hotwords_file()

        new_recognizer = self._create_recognizer(hotwords_file, self._hotwords_score)

        with self._recognizer_lock:
            if self._stream_recognizers:
                # 构建期间出现了新活跃 stream（用户恰好唤醒/转写）——放弃替换，稍后重试
                logger.info("热词热更新放弃：构建期间出现活跃 stream")
                return False
            self._recognizer = new_recognizer

        logger.info("热词热更新完成 (hotwords_file=%s)", hotwords_file or "(无热词)")
        return True

    def create_stream(self):
        """为实时转写创建独立的 sherpa-onnx stream 实例

        返回的 stream 与创建它的 recognizer 快照绑定（登记进活跃集合），
        热词热更新重建 recognizer 不会影响已创建 stream 的继续使用；
        调用方通过 feed_stream/finalize_stream 操作该 stream。
        """
        with self._recognizer_lock:
            recognizer = self._recognizer
            stream = recognizer.create_stream()
            self._stream_recognizers[stream] = recognizer
        return stream

    def _recognizer_for(self, stream):
        """返回创建该 stream 的 recognizer 快照（活跃 stream 专属，防热更新后错配）"""
        with self._recognizer_lock:
            return self._stream_recognizers.get(stream) or self._recognizer

    def feed_stream(self, stream, pcm_chunk: np.ndarray) -> str:
        """向实时 stream 喂入一段 PCM 并取部分（实时）识别结果

        参数:
            stream: create_stream() 返回的 sherpa-onnx stream
            pcm_chunk: int16 或 float32 的 numpy 数组（单声道 16kHz）

        返回:
            当前部分识别文本（可能为空字符串）
        """
        # 归一化到 float32 [-1, 1]
        if pcm_chunk.dtype == np.int16:
            samples = pcm_chunk.astype(np.float32) / 32768.0
        elif pcm_chunk.dtype == np.float32:
            peak = max(abs(pcm_chunk.max()), abs(pcm_chunk.min())) if pcm_chunk.size else 0.0
            samples = pcm_chunk if peak <= 1.0 else pcm_chunk / peak
        else:
            samples = pcm_chunk.astype(np.float32) / 32768.0

        recognizer = self._recognizer_for(stream)
        stream.accept_waveform(16000, samples)
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)

        result = recognizer.get_result(stream)
        return result.strip() if isinstance(result, str) else result.text.strip()

    def finalize_stream(self, stream) -> str:
        """结束一段实时识别，取最终文本（含尾部不足一帧的残余）

        同时把该 stream 从活跃集合注销，允许热词热更新后续执行。
        """
        recognizer = self._stream_recognizers.pop(stream, None) or self._recognizer
        try:
            # 标记输入结束并清空内部状态，确保取到尾部结果
            while recognizer.is_ready(stream):
                recognizer.decode_stream(stream)
            result = recognizer.get_result(stream)
            return result.strip() if isinstance(result, str) else result.text.strip()
        finally:
            # 防御：异常路径也确保注销，避免活跃集合残留阻塞热词热更新
            self._stream_recognizers.pop(stream, None)

    def add_punctuation(self, text: str) -> str:
        """为无标点文本恢复标点（sherpa-onnx CT-Transformer 模型）

        模型缺失、为空或推理异常时**原样返回原文**，确保永远不阻断 ASR 主链路。

        参数:
            text: 待加标点的纯文本

        返回:
            加标点后的文本；不可用时返回原文
        """
        if not text or self._punct is None:
            return text
        try:
            return self._punct.add_punctuation(text)
        except Exception as e:
            logger.warning("标点恢复失败，返回原文: %s", e)
            return text

    def transcribe_bytes(
        self,
        raw: bytes,
        preprocess: str = "auto",
        source: str = "web",
        keep: bool = False,
        original_name: str = "unknown",
    ) -> dict:
        """文件转写：解码 → 预处理 → 分块送 ASR → 落盘（可选）

        参数:
            raw: 上传文件的原始字节流
            preprocess: 预处理级别（auto/l0/l0l1/none）
            source: 调用方标识（web/service）
            keep: 是否保存原始文件到 uploads/
            original_name: 原始文件名

        返回:
            {text, duration, segments, preprocess_applied}

        异常:
            DecodeError: 解码失败（→ 上层映射 400）
        """
        # 串行锁：同一时刻只一个转写任务
        with self._transcribe_lock:
            return self._do_transcribe(raw, preprocess, source, keep, original_name)

    def _do_transcribe(
        self,
        raw: bytes,
        preprocess: str,
        source: str,
        keep: bool,
        original_name: str,
    ) -> dict:
        """实际转写逻辑（在串行锁保护下执行）"""
        # 1. 解码
        pcm, sample_rate = self._decode_audio(raw)
        duration = len(pcm) / sample_rate

        # 2. 预处理
        applied_level = "none"
        if preprocess != "none":
            try:
                from asr.preprocess import preprocess as run_preprocess
                pcm, applied_level = run_preprocess(pcm, sample_rate, preprocess)
            except Exception as e:
                logger.warning("预处理失败，降级跳过: %s", e)
                applied_level = "none"

        # 3. 确保重采样到 16kHz（预处理层可能已完成，这里兜底）
        if sample_rate != 16000:
            pcm = self._resample(pcm, sample_rate, 16000)
            sample_rate = 16000

        # 4. 确保单声道
        if pcm.ndim > 1:
            pcm = pcm.mean(axis=1)

        # 5. 分块喂数据给 ASR（使用 recognizer 快照 + 活跃 stream 注册，
        #    与热词热更新 reload_hotwords 并发安全：转写期间不会替换 recognizer）
        with self._recognizer_lock:
            recognizer = self._recognizer
            stream = recognizer.create_stream()
            self._stream_recognizers[stream] = recognizer
        try:
            # sherpa-onnx 期望 float32，归一化到 [-1, 1]
            if pcm.dtype != np.float32:
                pcm_float = pcm.astype(np.float32)
                if pcm.dtype == np.int16:
                    pcm_float = pcm_float / 32768.0
                elif pcm.dtype == np.int32:
                    pcm_float = pcm_float / 2147483648.0
            else:
                pcm_float = pcm
                # 兜底：如果 float32 值域超出 [-1,1]，做归一化
                if abs(pcm_float.max()) > 1.0 or abs(pcm_float.min()) > 1.0:
                    peak = max(abs(pcm_float.max()), abs(pcm_float.min()))
                    pcm_float = pcm_float / peak

            # 分块喂帧（0.5s/块 = 8000 samples @ 16kHz）
            chunk_size = int(0.5 * sample_rate)
            offset = 0
            while offset < len(pcm_float):
                chunk = pcm_float[offset : offset + chunk_size]
                stream.accept_waveform(sample_rate, chunk)
                offset += chunk_size

                # 每喂一块后尝试解码
                while recognizer.is_ready(stream):
                    recognizer.decode_stream(stream)

            # 最后一次解码（取尾部结果）
            while recognizer.is_ready(stream):
                recognizer.decode_stream(stream)

            # 获取最终文字（sherpa-onnx >= 1.10 的 get_result 直接返回 str）
            result = recognizer.get_result(stream)
            text = result.strip() if isinstance(result, str) else result.text.strip()
        finally:
            # 无论成功失败都注销活跃 stream，不阻塞后续热词热更新
            self._stream_recognizers.pop(stream, None)

        # 5.5 标点恢复（缺失/异常时自动降级，不影响结果返回）
        text = self.add_punctuation(text)

        # 6. 落盘（可选）
        if keep:
            save_upload(raw, source, original_name)

        log_text = (
            "文字='%s'" % text[:50] if _LOG_TRANSCRIPTION_TEXT
            else "文字已脱敏(len=%d)" % len(text)
        )
        logger.info(
            "转写完成: %s, 时长=%.1fs, 预处理=%s, 来源=%s, keep=%s",
            log_text, duration, applied_level, source, keep,
        )

        return {
            "text": text,
            "duration": duration,
            "segments": [],  # 规划版本为空，后续填充
            "preprocess_applied": applied_level,
        }

    def _decode_audio(self, raw: bytes) -> tuple[np.ndarray, int]:
        """解码音频字节流为 PCM numpy 数组

        使用 miniaudio 解码 MP3/WAV，失败抛 DecodeError。

        返回:
            (pcm_ndarray, sample_rate) — pcm 可能为 float32 或 int16
        """
        try:
            import miniaudio

            # miniaudio.decode() 返回 DecodeResult，含 samples 和 sample_format
            result = miniaudio.decode(raw, sample_rate=16000, nchannels=1, output_format=miniaudio.SampleFormat.SIGNED16)

            # samples 是 int16 列表
            pcm = np.array(result.samples, dtype=np.int16)
            sample_rate = result.sample_rate

            if len(pcm) == 0:
                raise DecodeError("解码结果为空（音频可能损坏）")

            return pcm, sample_rate

        except ImportError:
            logger.warning("miniaudio 未安装，尝试使用 soundfile 作为回退")
            return self._decode_with_soundfile(raw)
        except Exception as e:
            raise DecodeError(f"音频解码失败: {e}")

    def _decode_with_soundfile(self, raw: bytes) -> tuple[np.ndarray, int]:
        """soundfile 回退解码（仅支持 WAV，不支持 MP3）"""
        try:
            import soundfile as sf
            import io

            pcm, sample_rate = sf.read(io.BytesIO(raw), dtype="int16")
            return pcm, sample_rate
        except ImportError:
            raise DecodeError("miniaudio 和 soundfile 均不可用，无法解码音频")
        except Exception as e:
            raise DecodeError(f"soundfile 解码失败（仅支持 WAV）: {e}")

    def _resample(self, pcm: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        """简单重采样：线性插值"""
        if orig_sr == target_sr:
            return pcm
        ratio = target_sr / orig_sr
        orig_len = len(pcm)
        target_len = int(orig_len * ratio)
        indices = np.linspace(0, orig_len - 1, target_len)
        return np.interp(indices, np.arange(orig_len), pcm.astype(np.float64)).astype(pcm.dtype)

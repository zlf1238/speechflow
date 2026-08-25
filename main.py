"""speechflow 主入口

7×24 小时监听麦克风，检测唤醒词后进行语音转文字。

运行方式：
  python main.py

注册为 Windows 服务（使用 NSSM）：
  nssm install speechflow "python main.py"
"""

import concurrent.futures
import logging
import queue
import signal
import sys
import time
from collections import deque
from typing import Optional, Any

import numpy as np

# 项目根目录：统一从 utils.paths 引用（目录结构调整只改一处）
from utils.paths import PROJECT_ROOT as ROOT_DIR

from audio.capture import AudioCapture, AudioCaptureError
from utils.config import load_config
from utils.ipc import IPCServer
from utils.logger import setup_logger
from wakeword.detector import WakeWordDetector, WakeWordDetectorError

logger = logging.getLogger("wakeflow.main")

# ── 监听状态指示相关常量（承接需求 §2.6，固化到代码）──
SILENCE_FALLBACK_SECONDS = 2.0     # 静音回落阈值：连续静音 ≥ 2s 回落 idle
LISTENING_MIN_DISPLAY_SECONDS = 0.8  # 聆听中最短展示 0.8s，避免鬼影闪烁

# 聆听绝对超时兜底：无论是否有声，listening 超过该时长强制回落。
# 防止高底噪环境下固定能量阈值判定"恒有声"导致状态机永不回落（唤醒一次系统失能）。
MAX_LISTENING_SECONDS = 15.0

# 静音判定阈值（轻量能量检测，不引入 VAD 模型）。
# int16 RMS 低于绝对下限视为静音帧（无底噪基线时的固定阈值兜底）。
VOICE_RMS_THRESHOLD = 200.0
VOICE_RMS_THRESHOLD_FLOOR = 160.0  # 自适应判定下限：防止极端安静时基线过低导致误判人声

# 自适应底噪判定参数：进入 listening 时取唤醒前缓冲音频的 RMS 低分位作为底噪基线，
# 人声判定 = rms > max(noise_floor * NOISE_FLOOR_FACTOR, VOICE_RMS_THRESHOLD_FLOOR)
NOISE_FLOOR_PROBE_SECONDS = 1.0   # 底噪采样使用的缓冲音频时长
NOISE_FLOOR_PERCENTILE = 20       # 底噪基线取缓冲帧 RMS 的分位数（抗偶发人声/突发噪声干扰）
NOISE_FLOOR_FACTOR = 2.5          # 人声判定倍率（高于底噪基线 2.5 倍视为人声）


class WakeFlowListener:
    """唤醒词监听器主控制器

    协调音频捕获、唤醒词检测、ASR 引擎等模块，sherpa-onnx 统一技术栈。
    监听状态指示：idle / listening，由主循环驱动 state_changed 广播。
    """

    def __init__(self, config_path: Optional[str] = None):
        # 默认使用项目根目录下的 config.yaml，避免工作目录不同导致找不到配置
        self._config_path = config_path or str(ROOT_DIR / "config.yaml")
        self.config = load_config(self._config_path)
        self.logger = setup_logger(self.config)
        self._running = False
        self._is_processing = False  # 是否正在处理唤醒后流程
        self._detection_history: list[dict] = []  # 检测历史记录
        self._last_detection = None  # 最近一次检测

        # ── 监听状态指示 ──
        self._listen_state = "idle"           # idle / listening
        self._listening_start_time: Optional[float] = None  # 进入 listening 的时间戳
        self._silence_start_time: Optional[float] = None    # 静音开始的时间戳
        self._asr_stream = None               # 实时转写 stream（listening 期间存在）
        self._noise_floor: Optional[float] = None  # 最近一次进入 listening 时估算的底噪基线

        # ── VAD 判停（裁决 A：读配置，默认取常量）──
        self._vad = None  # VADDetector 或 None（None 时回退能量检测）
        self._max_listening_seconds = float(self.config.get("wake_word", {}).get(
            "max_listening_seconds", MAX_LISTENING_SECONDS))
        self._silence_fallback_seconds = float(self.config.get("wake_word", {}).get(
            "silence_fallback_seconds", SILENCE_FALLBACK_SECONDS))

        # 音频队列丢帧计数（声卡回调线程写入，主循环心跳/status 报告）
        self._dropped_frames = 0

        # 主循环异常可观测（连续同类异常升级 critical）
        self._consecutive_errors = 0
        self._last_error_type: Optional[str] = None

        # 热词热更新排队标志（web 端增删唤醒词后置位，主循环空闲时执行）
        self._hotwords_pending = False

        # 音频帧队列（音频捕获回调 → 主循环）
        self._frame_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=100)

        # 音频缓冲区（deque，固定最大长度 ≈ pre_trigger_seconds 秒）
        buffer_seconds = self.config["buffer"]["pre_trigger_seconds"]
        self._sample_rate = int(self.config["audio"]["sample_rate"])
        samples_per_frame = int(self._sample_rate * 0.08)
        buffer_frames = int(buffer_seconds * self._sample_rate / samples_per_frame)
        self._audio_buffer: deque[np.ndarray] = deque(maxlen=buffer_frames)

        # ── 后台转写线程（裁决 A：主循环不阻塞）──
        self._transcribe_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="transcribe")
        self._segment_buffer: list = []   # 整段缓冲（预喂 3s + listening 累积）
        self._transcribing = False        # 单轮语义标志：转写期间忽略再次判停
        self._listen_epoch = 0            # 代际计数：每次进入 listening +1，隔离过期转写任务

        # 各模块实例
        self._capture: Optional[AudioCapture] = None
        self._detector: Optional[WakeWordDetector] = None
        self._ipc: Optional[IPCServer] = None
        self._asr: Optional[Any] = None  # OfflineASR 实例

    def _find_free_port(self, base: int, max_tries: int = 20) -> int:
        """从 base 起探测空闲端口（被占用则顺延）；全部被占时返回 base 交由 Uvicorn 报错"""
        import socket as _socket
        for port in range(base, base + max_tries):
            with _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM) as s:
                try:
                    s.bind(("127.0.0.1", port))
                    return port
                except OSError:
                    continue
        return base

    def start(self):
        """启动所有模块，进入主循环"""
        logger.info("=" * 50)
        logger.info("speechflow 启动中...")
        logger.info("=" * 50)

        # ── 初始化 ASR 引擎（主流程保护：失败不崩程序）──
        self._init_asr()

        # ── 初始化 uploads 清理任务 ──
        self._init_uploads_cleanup()

        # 启动 Web 管理后台（注入 asr 参数）
        # 端口 = ipc.port + 1；被占用时顺延找下一个空闲端口（防端口冲突导致 Web 不可用）
        try:
            base_port = self.config.get("ipc", {}).get("port", 19530) + 1
            web_port = self._find_free_port(base_port)
            from web.server import WebServer
            web_server = WebServer(self, asr=self._asr, ipc=self._ipc, port=web_port)
            web_server.start()
            self._web_server = web_server
            logger.info("Web 管理后台: http://127.0.0.1:%d%s", web_port,
                        f"（端口 {base_port} 被占用，已顺延）" if web_port != base_port else "")
        except Exception as e:
            logger.warning("Web 管理后台启动失败: %s", e)

        try:
            self._init_modules()
        except Exception as e:
            logger.critical("初始化失败: %s", e, exc_info=True)
            sys.exit(1)

        self._running = True
        logger.info("监听已启动，等待唤醒词...")

        # 注册信号处理
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

        # 主循环
        self._main_loop()

    def _init_asr(self):
        """初始化 ASR 引擎（主流程保护：失败仅记日志，asr=None 不崩程序）"""
        try:
            from asr.engine import ASREngine
            from asr.offline import OfflineASR

            cfg_asr = self.config.get("sherpa", {}).get("asr", {})
            model_dir = cfg_asr.get("streaming_model_dir", "models/asr-zipformer-zh-int8")
            endpoint_config = self.config.get("sherpa", {}).get("endpoint", {})
            # 标点模型路径：配置可选，缺省由 ASREngine 使用默认路径并自动降级
            punct_model_path = cfg_asr.get("punctuation_model")
            # 热词偏置分数：用于同音字纠错（如 小新 vs 小心），缺省 2.0
            hotwords_score = float(cfg_asr.get("hotwords_score", 2.0))

            engine = ASREngine(
                model_dir=model_dir,
                endpoint_config=endpoint_config,
                punct_model_path=punct_model_path,
                hotwords_score=hotwords_score,
            )
            self._asr = OfflineASR(engine)
            logger.info("ASR 引擎初始化成功")
        except Exception as e:
            logger.warning("ASR 引擎初始化失败（7×24 主链路优先，唤醒检测不受影响）: %s", e)
            self._asr = None

    def _init_uploads_cleanup(self):
        """初始化 uploads/ 清理任务：启动扫描 + 每日定时"""
        try:
            from asr.uploads import init_uploads_cleanup
            init_uploads_cleanup()
        except Exception as e:
            logger.warning("uploads 清理任务初始化失败: %s", e)

    def stop(self):
        """优雅停止所有模块"""
        logger.info("正在停止...")
        self._running = False

        if self._capture:
            self._capture.stop()
        if self._ipc:
            self._ipc.stop()

        logger.info("speechflow 已停止")

    def stop_capture(self):
        """暂停音频捕获（用于训练时释放麦克风）"""
        if self._capture:
            self._capture.stop()
            logger.info("音频捕获已暂停")

    def start_capture(self):
        """恢复音频捕获（训练完成后重新启动）"""
        if self._capture:
            self._capture.start()
            logger.info("音频捕获已恢复")

    def _init_modules(self):
        """初始化所有模块"""
        cfg = self.config
        sample_rate = cfg["audio"]["sample_rate"]

        # VAD 判停（裁决 A：读配置 vad_model；缺失时 create_vad 返回 None 降级能量检测）
        from vad import create_vad
        vad_model = cfg.get("sherpa", {}).get("asr", {}).get("vad_model")
        self._vad = create_vad(vad_model) if vad_model else None

        # 唤醒词检测器（sherpa-onnx KeywordSpotter）
        # threshold 从配置读取（设置页 sensitivity 映射写入）；keywords_score 固化为类常量
        self._detector = WakeWordDetector(
            model_dir=cfg["sherpa"]["kws"]["model_dir"],
            keywords_file=cfg["sherpa"]["kws"]["keywords_file"],
            cooldown_seconds=cfg.get("wake_word", {}).get("cooldown_seconds", 3),
            threshold=cfg.get("wake_word", {}).get("threshold"),
        )

        # IPC 服务器
        if cfg["ipc"]["enabled"]:
            self._ipc = IPCServer(port=cfg["ipc"]["port"])
            self._ipc.start()
            # Web 管理后台先于 IPC 创建（当时 self._ipc 为 None），此处回填，
            # 使 /ws/asr 能订阅实时转写事件
            if getattr(self, "_web_server", None) is not None:
                self._web_server.set_ipc(self._ipc)

        # 音频捕获（最后启动，确保其他模块就绪）
        self._capture = AudioCapture(
            sample_rate=sample_rate,
            channels=cfg["audio"]["channels"],
            callback=self._audio_callback,
            device=cfg["audio"].get("device"),
        )
        self._capture.start()

    def _audio_callback(self, audio_frame: np.ndarray):
        """音频捕获回调（在 sounddevice 后台线程中调用）

        将音频帧放入队列供主循环处理，同时写入音频缓冲区。
        """
        if not self._running:
            return

        # 写入音频缓冲区（deque 自动丢弃最旧的数据）
        self._audio_buffer.append(audio_frame)

        # 放入队列（非阻塞，队列满时丢弃并计数——丢帧在 7×24 监听下意味着
        # 可能漏掉唤醒词，必须可观测：心跳日志 + /api/status 报告）
        try:
            self._frame_queue.put_nowait(audio_frame)
        except queue.Full:
            self._dropped_frames += 1

    def request_hotwords_reload(self):
        """请求热词热更新（web 端增删/启停唤醒词后调用）

        仅置位标志，实际重建由主循环在空闲（idle 且未处理）时执行，
        避免在 Web 请求线程内执行秒级 ONNX 重建、也避免打断进行中的聆听。
        """
        if self._asr is None:
            logger.info("ASR 未就绪，跳过热词热更新")
            return
        self._hotwords_pending = True
        logger.info("热词热更新已排队（空闲时执行）")

    def _maybe_reload_hotwords(self):
        """主循环内执行热词热更新（每帧检查，空闲时触发）

        - 仅在 idle 且未处理、ASR 就绪时尝试；
        - reload_hotwords() 返回 False（存在活跃 stream，如文件转写进行中）
          时保持 pending，下一帧重试；
        - 异常时取消本次请求，避免无限重试刷日志。
        """
        if not self._hotwords_pending:
            return
        if self._listen_state != "idle" or self._is_processing or self._asr is None:
            return
        try:
            ok = self._asr.reload_hotwords()
            if ok:
                self._hotwords_pending = False
                logger.info("热词热更新完成")
            # ok=False：存在活跃 stream（转写进行中），保持 pending 稍后重试
        except Exception as e:
            logger.warning("热词热更新失败，已取消本次请求: %s", e)
            self._hotwords_pending = False

    def _get_buffer_audio(self, seconds: float) -> np.ndarray:
        """从音频缓冲区取出最近 N 秒的音频"""
        if not self._audio_buffer:
            return np.array([], dtype=np.int16)

        samples_needed = int(seconds * self._sample_rate)
        all_samples = np.concatenate(list(self._audio_buffer))
        logger.info("缓冲诊断: deque元素=%d, 合并样本=%d, 需求=%d",
                     len(self._audio_buffer), len(all_samples), samples_needed)
        if len(all_samples) > samples_needed:
            return all_samples[-samples_needed:]
        return all_samples

    def _clear_buffer(self):
        """清空音频缓冲区"""
        self._audio_buffer.clear()

    def _energy_is_voice(self, frame: np.ndarray) -> bool:
        """轻量能量检测（原 _is_voice_frame 逻辑，VAD 缺失时回退）

        判定逻辑：int16 RMS 高于自适应底噪基线 × NOISE_FLOOR_FACTOR
        （且不低于绝对下限 VOICE_RMS_THRESHOLD_FLOOR）视为人声。
        底噪基线在每次进入 listening 时由缓冲音频估算；无基线时回退固定阈值。
        避免固定阈值在底噪偏高环境下判定"恒有声"导致 listening 永不回落。
        """
        rms = float(np.sqrt(np.mean(frame.astype(np.float32) ** 2)))
        if self._noise_floor is not None:
            threshold = max(
                self._noise_floor * NOISE_FLOOR_FACTOR,
                VOICE_RMS_THRESHOLD_FLOOR,
            )
        else:
            threshold = VOICE_RMS_THRESHOLD
        return rms > threshold

    def _is_voice_frame(self, frame: np.ndarray) -> bool:
        """判定人声帧：VAD 优先，缺失/失败时回退能量检测（不中断主流程）"""
        # getattr 防御：测试以 __new__ 构造的实例无 _vad（__init__ 已设 None 时语义等价）
        vad = getattr(self, "_vad", None)
        if vad is not None:
            try:
                samples = frame.astype(np.float32) / 32768.0
                return vad.process(samples)
            except Exception as e:
                logger.warning("VAD 判定失败，降级回能量检测: %s", e)
                self._vad = None
        return self._energy_is_voice(frame)

    def _process_listening_frame(self, frame: np.ndarray):
        """处理 listening 状态下的一帧：VAD 判停 + 静音计时（主循环调用）"""
        # 每帧先累积整段缓冲（裁决 A：在 VAD 判停之前 append）
        self._segment_buffer.append(frame)
        is_voice = self._is_voice_frame(frame)

        if is_voice:
            self._silence_start_time = None
        else:
            if self._silence_start_time is None:
                self._silence_start_time = time.time()
            elapsed_silence = time.time() - self._silence_start_time
            elapsed_display = time.time() - self._listening_start_time
            # 裁决 A/B：判停走 _finalize_listening（后台提交，不立即回落，
            # 回落由转写完成回调 finally 执行）；转写期间忽略再次判停（单轮语义）
            if (not self._transcribing) and elapsed_silence >= self._silence_fallback_seconds \
               and elapsed_display >= LISTENING_MIN_DISPLAY_SECONDS:
                self._finalize_listening()

        # 绝对超时兜底（读配置，默认 15s）
        if self._listen_state == "listening" and self._listening_start_time is not None:
            if time.time() - self._listening_start_time >= self._max_listening_seconds:
                logger.warning("聆听超时 %.0fs，强制回落 idle", self._max_listening_seconds)
                self._fallback_to_idle()

    def _estimate_noise_floor(self) -> Optional[float]:
        """用唤醒前缓冲音频估算底噪基线（帧 RMS 低分位，抗偶发人声/突发噪声干扰）

        返回 None 表示无法估算（缓冲为空等），调用方回退固定阈值。
        """
        if not self._audio_buffer:
            return None
        try:
            frames = list(self._audio_buffer)
            rms_values = [
                float(np.sqrt(np.mean(f.astype(np.float32) ** 2)))
                for f in frames
                if f.size
            ]
            if not rms_values:
                return None
            return float(np.percentile(rms_values, NOISE_FLOOR_PERCENTILE))
        except Exception as e:
            logger.warning("底噪基线估算失败，回退固定阈值: %s", e)
            return None

    def _fallback_to_idle(self):
        """超时/兜底回落：丢弃整段缓冲，不提交转写（§2.2 转移表）"""
        self._segment_buffer = []   # 丢弃缓冲
        self._transcribing = False  # 超时回落复位单轮标志（防悬挂抑制新周期判停）
        self._set_listen_state("idle")
        self._silence_start_time = None
        self._listening_start_time = None
        if self._detector is not None:
            try:
                self._detector.reset()
                self._detector.reset_cooldown()
            except Exception as e:
                logger.warning("回落时 KWS 重置失败: %s", e)

    def _set_listen_state(self, state: str, wake_word: Optional[str] = None):
        """设置监听状态并广播 state_changed 事件

        参数:
            state: idle / listening
            wake_word: 进入 listening 时携带唤醒词；回落 idle 时为 None
        """
        if self._listen_state == state:
            return  # 状态未变，不广播

        old_state = self._listen_state
        self._listen_state = state

        logger.info("监听状态变化: %s → %s (wake_word=%s)", old_state, state, wake_word)

        # IPC 广播 state_changed（对齐需求 §3.2）
        if self._ipc:
            self._ipc.broadcast({
                "event": "state_changed",
                "state": state,
                "wake_word": wake_word if state == "listening" else None,
                "timestamp": time.time(),
            })

    def _main_loop(self):
        """主循环：持续从队列取帧，检测唤醒词，处理唤醒后流程 + 监听状态回落"""
        frame_count = 0
        while self._running:
            try:
                # 取一帧音频（带超时，使循环可被中断）
                try:
                    frame = self._frame_queue.get(timeout=0.5)
                except queue.Empty:
                    # 即使没有帧，也要检查 listening 超时回落
                    self._check_listening_fallback()
                    continue

                frame_count += 1
                # 每 1000 帧（约 80 秒）打印心跳日志（降频避免 7×24 刷屏）
                if frame_count % 1000 == 0:
                    qsize = self._frame_queue.qsize()
                    buf_frames = len(self._audio_buffer)
                    buf_seconds = buf_frames * len(frame) / self._sample_rate if buf_frames > 0 else 0
                    logger.info("心跳: 帧#%d, 队列=%d, 缓冲帧=%d (%.1fs), 状态=%s, 处理中=%s, 丢帧=%d",
                                frame_count, qsize, buf_frames, buf_seconds,
                                self._listen_state, self._is_processing, self._dropped_frames)

                # 热词热更新（空闲时执行，不打断聆听）
                self._maybe_reload_hotwords()

                # ── 监听状态回落逻辑 ──
                if self._listen_state == "listening":
                    self._process_listening_frame(frame)

                # ── 唤醒词检测 ──
                # 无论是否正在处理，都持续把音频喂给检测器
                # 仅在 idle 状态才对命中结果做响应（方案 A：listening 期间冷却期暂停）
                wake_word = self._detector.process(frame)
                if wake_word is not None and self._listen_state == "idle":
                    self._on_wakeword_detected(wake_word)

            except Exception as e:
                # 可观测性：附加状态上下文；同一异常连续多次升级为 critical
                error_type = type(e).__name__
                if error_type == self._last_error_type:
                    self._consecutive_errors += 1
                else:
                    self._last_error_type = error_type
                    self._consecutive_errors = 1
                log_fn = logger.critical if self._consecutive_errors >= 3 else logger.error
                suffix = (
                    f"（连续 {self._consecutive_errors} 次同类异常，请检查配置/音频链路）"
                    if self._consecutive_errors >= 3 else ""
                )
                log_fn("主循环异常: %s (类型=%s, 状态=%s, 处理中=%s, 帧#%d)%s",
                       e, error_type, self._listen_state, self._is_processing,
                       frame_count, suffix, exc_info=True)

    def _check_listening_fallback(self):
        """检查 listening 状态是否超时回落（用于帧队列空时也能回落）

        两条回落路径（都走 _fallback_to_idle 统一封装）：
          1. 静音超时：有静音计时且持续静音 ≥ SILENCE_FALLBACK_SECONDS；
          2. 绝对超时：listening 总时长 ≥ MAX_LISTENING_SECONDS（无论是否有声，
             防高底噪环境下恒有声导致状态机永不回落）。
        """
        if self._listen_state != "listening":
            return

        now = time.time()
        elapsed_display = now - self._listening_start_time
        if elapsed_display < LISTENING_MIN_DISPLAY_SECONDS:
            return

        if self._silence_start_time is not None:
            if now - self._silence_start_time >= SILENCE_FALLBACK_SECONDS:
                self._fallback_to_idle()
                return

        if elapsed_display >= MAX_LISTENING_SECONDS:
            logger.warning("聆听超时 %.0fs（队列空闲检查），强制回落 idle", elapsed_display)
            self._fallback_to_idle()

    def _get_buffered_pcm(self) -> Optional[np.ndarray]:
        """拼接整段缓冲（预喂 3s + listening 累积）为 numpy 副本；空返回 None"""
        if not self._segment_buffer:
            return None
        return np.concatenate(self._segment_buffer)

    def _finalize_listening(self):
        """VAD 判停后：提交整段 PCM 到后台线程识别（主循环不阻塞）"""
        pcm = self._get_buffered_pcm()  # 取整段缓冲副本（含唤醒前 3s）
        self._segment_buffer = []       # 立即清空整段缓冲（防转写期间新音频混入）
        if pcm is None or len(pcm) == 0:
            self._set_listen_state("idle")
            return
        self._transcribing = True       # 单轮语义
        epoch = self._listen_epoch      # 捕获当前代际（旧代际任务不得碰新周期状态）
        self._transcribe_executor.submit(self._run_transcribe_task, pcm, epoch)

    def _run_transcribe_task(self, pcm, epoch):
        """后台线程执行识别 + 广播（持 _transcribe_lock，串行）"""
        try:
            result = self._audio_processor.transcribe(
                pcm, sr=16000, enhanced=False, normalize=True)
            text = result["text"]
            if self._ipc:
                self._ipc.broadcast({
                    "event": "final_text",
                    "text": text,
                    "timestamp": time.time(),
                })
            if self._detection_history:
                self._detection_history[-1]["text"] = text
        except Exception as e:
            logger.warning("后台转写失败: %s", e)
        finally:
            # 旧代际任务（新唤醒周期已开始）：放弃后处理，不回落/不清缓冲/不复位
            if epoch != self._listen_epoch:
                return
            # 回落 idle（识别完成后）+ 清残留缓冲 + 单轮标志复位 + KWS 重置（方案 B）
            self._set_listen_state("idle")
            self._silence_start_time = None
            self._listening_start_time = None
            self._segment_buffer = []   # 清空转写期间累积的残留缓冲
            self._transcribing = False
            if self._detector is not None:
                try:
                    self._detector.reset()
                    self._detector.reset_cooldown()
                except Exception:
                    pass

    def _on_wakeword_detected(self, wake_word: str):
        """唤醒词命中后的处理流程

        1. 进入 listening 状态 + IPC 广播 state_changed
        2. IPC 广播唤醒事件 wakeword_detected
        3. 取唤醒前缓冲音频
        4. 清理缓冲区和检测器状态
        5. 方案 A：listening 期间不调用 reset_cooldown（暂停冷却期）
        """
        # sherpa-onnx KWS 为阈值二值触发，无置信度，日志如实标注"按阈值触发"
        logger.info("=== 唤醒词命中: %s (按阈值触发, threshold=%.2f) ===",
                    wake_word, self._detector.threshold)

        # ── 进入 listening 状态 ──
        self._set_listen_state("listening", wake_word=wake_word)
        self._listen_epoch += 1  # 新代际：使上一周期仍在跑的后台转写任务过期
        self._listening_start_time = time.time()
        self._silence_start_time = None  # 进入 listening 时重置静音计时

        # 估算底噪基线（自适应人声判定；估算失败回退固定阈值，不影响主流程）
        self._noise_floor = self._estimate_noise_floor()
        if self._noise_floor is not None:
            threshold = max(self._noise_floor * NOISE_FLOOR_FACTOR,
                            VOICE_RMS_THRESHOLD_FLOOR)
            logger.info("底噪基线 RMS=%.1f，本次聆听人声判定阈值=%.1f",
                        self._noise_floor, threshold)

        # 记录唤醒历史
        record = {
            "wake_word": wake_word,
            "confidence": None,  # sherpa-onnx KWS 无置信度，恒为 null（Web 契约保留该字段）
            "success": True,
            "timestamp": time.time(),
        }
        self._last_detection = record
        self._detection_history.append(record)
        if len(self._detection_history) > 200:
            self._detection_history = self._detection_history[-200:]

        self._is_processing = True

        try:
            # IPC 广播：唤醒事件
            if self._ipc:
                self._ipc.broadcast({
                    "event": "wakeword_detected",
                    "wake_word": wake_word,
                    "timestamp": time.time(),
                })
                # 广播实时文字起始（空文本，UI 可清屏）
                self._ipc.broadcast({
                    "event": "realtime_text",
                    "text": "",
                    "wake_word": wake_word,
                    "timestamp": time.time(),
                })

            # 取唤醒前缓冲音频（为实时转写预喂，避免开头丢字）
            pre_audio = self._get_buffer_audio(
                self.config["buffer"]["pre_trigger_seconds"]
            )
            logger.info("取缓冲音频: %d 样本 (%.1f 秒)",
                        len(pre_audio), len(pre_audio) / self._sample_rate)

            # 预喂进整段缓冲（裁决 A）：唤醒前 pre_trigger 秒音频（int16）
            self._segment_buffer = [pre_audio]  # pre_audio 为唤醒前 pre_trigger 秒缓冲（int16）

            # 缓冲音频不足 1 秒时跳过处理（但仍可继续 listening 收后续语音）
            min_pre_seconds = 1.0
            if len(pre_audio) < int(min_pre_seconds * self._sample_rate):
                logger.warning("缓冲音频不足 %.1f 秒 (%.1f 秒)，将仅转写后续语音",
                               min_pre_seconds, len(pre_audio) / self._sample_rate)

            # 为实时转写创建独立的 ASR stream（与 Web 上传共用同一 recognizer 但不同 stream）
            # 先预喂唤醒前缓冲音频，再进入主循环持续喂后续帧
            if self._asr is not None:
                try:
                    self._asr_stream = self._asr.create_stream()
                    if len(pre_audio) > 0:
                        self._asr.feed_stream(self._asr_stream, pre_audio)
                except Exception as e:
                    logger.warning("创建 ASR stream 失败，本次不输出实时文字: %s", e)
                    self._asr_stream = None

            # 清理 KWS 缓冲区与检测器状态，准备下一次唤醒（不影响 ASR stream）
            self._clear_buffer()
            self._detector.reset()
            # 方案 A：listening 期间暂停冷却期——不调用 reset_cooldown
            # 冷却期回落完全由「静音 ≥ 2s」决定，不在 listening 期间推进冷却起点
            # （回落 idle 后冷却期自然过期，允许新的唤醒）
        finally:
            self._is_processing = False

    def _numpy_to_wav(self, audio: np.ndarray, sample_rate: int = 16000) -> bytes:
        """将 numpy 数组转为 WAV 格式字节流"""
        import struct

        num_samples = len(audio)
        data_size = num_samples * 2

        header = struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF",
            36 + data_size,
            b"WAVE",
            b"fmt ",
            16,
            1,
            1,
            sample_rate,
            sample_rate * 2,
            2,
            16,
            b"data",
            data_size,
        )
        return header + audio.tobytes()

    def _signal_handler(self, signum, frame):
        """信号处理函数"""
        logger.info("收到信号 %d，正在退出...", signum)
        self.stop()


def main():
    """程序入口"""
    listener = WakeFlowListener()
    try:
        listener.start()
    except KeyboardInterrupt:
        listener.stop()
    except Exception as e:
        logger.critical("程序异常退出: %s", e, exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()

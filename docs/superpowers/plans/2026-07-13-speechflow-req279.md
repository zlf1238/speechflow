# speechflow REQ-2.7/2.8/2.9 实施计划

> **面向 Agent 执行者：** 必需子技能：使用 superpower-subagent-driven-development（推荐）或 superpower-executing-plans 按任务逐项执行本计划。步骤使用复选框（`- [ ]`）语法进行跟踪。

**目标：** 将 speechflow 从"Zipformer 流式引擎 + 能量检测 + noisereduce 降噪"重构为"AudioProcessor 统一处理 + AudioRouter 路由 + SileroVAD 判停"的目标架构，实现 REQ-2.7（FM 增强转写）、REQ-2.8（带通滤波+脉冲抑制）、REQ-2.9（实时降噪+非流式整句识别）。

**架构：** 实时与文件两条路径统一汇聚到单个 `AudioProcessor`（标准化→OfflineSpeechDenoiser 降噪→[BPF→MEDFILT 增强级]→Paraformer 非流式识别→标点恢复）；`AudioRouter` 按来源(mic/file)+model 参数（auto/standard/enhanced）决策是否启用增强级；VAD（SileroVAD）先跑在固定数值归一后的帧上，判停由主循环上层计时器完成。转写执行放后台线程，主循环永不阻塞 KWS。

**技术栈：** sherpa-onnx（OfflineRecognizer.from_paraformer / OfflineSpeechDenoiser / SileroVad / OfflinePunctuation）、scipy（firwin 带通滤波、medfilt 中值滤波）、miniaudio（解码）、pytest。

**规格：**
- 需求文档：`docs/产品规格/speechflow-需求文档.md`（§2.2/§2.3/§2.6/§2.7/§2.8/§2.9/§3.1）
- 技术设计文档：`docs/技术设计/speechflow-技术设计文档.md`（§2.1/§2.2/§3.5/§3.6/§3.7/§3.8/§4/§5/§7/§8）

## 全局约束

- 采样率：全链路 16kHz（`config.yaml audio.sample_rate`，AudioCapture 经 PortAudio 请求，失败则程序启动报错硬退出）。
- 声道：Silero VAD 只接受单声道 `(batch,1,samples)`；单声道由 AudioCapture 层保证（channels=1 + indata[:,0]），下游无兜底。
- VAD 输入：固定数值归一（int16→float32 ÷32768），不做自适应音量归一（peak/RMS）。
- VAD 判停分工：VAD 只输出逐帧概率；静音计时（≥2s）、最短展示（≥0.8s）、15s 绝对超时均在 main.py 上层实现，不依赖 `SileroVadConfig.min_silence_duration`。冷却期作用域=回落后防重复：回落 idle 时调用 `detector.reset_cooldown()`（冷却起点=回落时刻），聆听中不被打断靠 idle gate（不依赖冷却期）。
- 转写执行：`transcribe()` 是 CPU 密集推理，必须放后台线程（主循环不阻塞）；实时与文件共用 `_transcribe_lock` 串行（谁先提交谁先执行）。
- 降级哲学：任一依赖缺失（GTCRN/VAD/标点/scipy）→ 降级跳过该级并打 `warning`，不中断主流程；仅解码失败返回 400。
- 对外契约不变：HTTP 错误码（400/413/415/422/503）、IPC 事件字段（wakeword_detected/state_changed/realtime_text/final_text/asr_result）保持不变。
- `preprocess` 参数目标架构取值：`auto`/`none`（`l0`/`l0l1` 已废弃）。
- `preprocess_applied` 回填唯一权威：`AudioProcessor.transcribe()` 内部（`"none"`/`"l0"`/`"l0+enhanced"`）。
- 模型文件：`models/paraformer-zh/`、`models/denoiser-gtcrn/model.onnx`、`models/vad/silero_vad.onnx`、`models/punct-zh/`（标点缺失降级）。
- 编码：所有文件 UTF-8，`newline="\n"`（Windows/WSL 统一 LF）。
- 测试运行：`pytest tests/ -v`（项目根目录）；单测不依赖真实麦克风/模型加载（用 stub/mock）。

---

### 任务 1：提取 uploads 清理与解码逻辑为独立模块

**文件：**
- 新建：`asr/uploads.py`
- 修改：`asr/engine.py`（删除已迁移的函数）

**接口：**
- 依赖输入：无（独立提取）
- 对外产出：`asr/uploads.py` 提供 `save_upload(raw: bytes, source: str, original_name: str) -> Optional[str]`、`init_uploads_cleanup() -> None`；`main.py` 与 `asr/processor.py` 依赖它们。

**背景：** 目标架构删除 `asr/engine.py`，但其承载的 uploads 清理（`save_upload`/`_cleanup_uploads_once`/`_start_daily_cleanup_timer`/`init_uploads_cleanup`）仍需保留。先独立成模块，避免后续删除 engine.py 时 import 断裂。

- [ ] **步骤 1：编写失败的测试**

新建 `tests/test_uploads.py`：

```python
"""uploads 落盘与清理测试"""
import time
from pathlib import Path

from asr import uploads


def test_save_upload_creates_file(tmp_path, monkeypatch):
    monkeypatch.setattr(uploads, "UPLOADS_DIR", str(tmp_path))
    path = uploads.save_upload(b"RIFF-test", "web", "test.wav")
    assert path is not None
    assert Path(path).exists()
    assert Path(path).read_bytes() == b"RIFF-test"
    # 路径含日期目录和 source 前缀
    assert "web_" in Path(path).name


def test_save_upload_sanitizes_filename(tmp_path, monkeypatch):
    monkeypatch.setattr(uploads, "UPLOADS_DIR", str(tmp_path))
    path = uploads.save_upload(b"data", "service", "../evil/..\\name.wav")
    assert path is not None
    # 不产生目录穿越
    assert "../" not in path and "..\\" not in path


def test_cleanup_removes_old_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(uploads, "UPLOADS_DIR", str(tmp_path))
    import datetime as dt
    old = tmp_path / (dt.date.today() - dt.timedelta(days=31)).isoformat()
    old.mkdir(parents=True)
    (old / "x.wav").write_bytes(b"x")
    new = tmp_path / dt.date.today().isoformat()
    new.mkdir(parents=True)
    uploads._cleanup_uploads_once()
    assert not old.exists()
    assert new.exists()
```

- [ ] **步骤 2：运行测试并确认其失败**

运行：`pytest tests/test_uploads.py -v`
预期：FAIL，提示 `ModuleNotFoundError: No module named 'asr.uploads'`

- [ ] **步骤 3：编写最小实现**

新建 `asr/uploads.py`，把 `asr/engine.py` 中的 `_cleanup_uploads_once`、`_start_daily_cleanup_timer`、`save_upload`、`init_uploads_cleanup` 原样迁移（含 `UPLOADS_DIR`/`UPLOADS_RETENTION_DAYS` 常量），import 改为 `from asr.uploads import ...` 无需改动函数体。

- [ ] **步骤 4：运行测试并确认其通过**

运行：`pytest tests/test_uploads.py -v`
预期：PASS（3 passed）

- [ ] **步骤 5：提交**

```bash
git add asr/uploads.py tests/test_uploads.py
git commit -m "refactor: extract uploads cleanup logic to asr/uploads.py"
```

---

### 任务 2：AudioProcessor 核心类（标准化 + Paraformer + 标点，暂不含降噪/增强）

**文件：**
- 新建：`asr/processor.py`
- 修改：`asr/engine.py`（保留但不被新代码引用）

**接口：**
- 依赖输入：任务 1 的 `asr/uploads.py`（`save_upload`/`init_uploads_cleanup`）
- 对外产出：
  - `asr/processor.py::AudioProcessor.__init__(model_dir: str, punct_model_path: Optional[str] = None)`
  - `AudioProcessor.transcribe(pcm: np.ndarray, sr: int, enhanced: bool = False, normalize: bool = True) -> dict`（返回 `{text, duration, segments, preprocess_applied}`）
  - `AudioProcessor.transcribe_bytes(raw: bytes, preprocess: str = "auto", source: str = "web", keep: bool = False, original_name: str = "unknown", model: str = "auto") -> dict`（返回 `{text, duration, segments, preprocess_applied, model_applied}`；`model` 参数驱动 enhanced 决策，本任务阶段直判，任务 11 替换为 ROUTER 接入）
  - `AudioProcessor.add_punctuation(text: str) -> str`
  - 模块级：`_normalize_pcm(pcm, sr) -> tuple[np.ndarray, int]`、`_decode_audio(raw) -> tuple[np.ndarray, int]`、`_resample(pcm, orig_sr, target_sr) -> np.ndarray`

**背景：** 这是核心任务。AudioProcessor 内部 5 步流水线，但**本任务只实现标准化(①)+Paraformer(④)+标点(⑤)**，降噪(②)和增强级(③)在后续任务接入（先留 `_denoiser=None` 跳过、`enhanced` 参数暂不生效但签名保留）。

- [ ] **步骤 1：编写失败的测试**

新建 `tests/test_processor.py`（用 stub 替代真实模型，避免依赖模型文件）：

```python
"""AudioProcessor 核心流水线测试（模型用 stub 替代）"""
import numpy as np
import pytest


class StubRecognizer:
    def create_stream(self):
        return object()

    def decode_stream(self, stream):
        pass

    def get_result(self, stream):
        return "你好世界"


class StubPunct:
    def add_punctuation(self, text):
        return text + "。"


@pytest.fixture
def processor(monkeypatch):
    import asr.processor as p
    # 替换模型构造，避免加载真实模型
    monkeypatch.setattr(p, "_create_recognizer", lambda self: StubRecognizer())
    monkeypatch.setattr(p, "_create_punct", lambda self: StubPunct())
    return p.AudioProcessor(model_dir="models/paraformer-zh")


def test_transcribe_normalizes_and_recognizes(processor):
    # 44.1kHz 立体声 int16 → 应被标准化为 16kHz 单声道再识别
    sr = 44100
    t = np.arange(int(0.1 * sr))
    stereo = np.stack([t.astype(np.float32), t.astype(np.float32)], axis=1)
    pcm = (stereo / 32768 * 32767).astype(np.int16)
    result = processor.transcribe(pcm, sr)
    assert result["text"] == "你好世界。"
    assert result["preprocess_applied"] == "l0"
    assert isinstance(result["duration"], float)


def test_transcribe_normalize_false_skips_standardization(processor):
    pcm = np.zeros(1600, dtype=np.int16)
    result = processor.transcribe(pcm, 16000, normalize=False)
    assert result["preprocess_applied"] == "none"


def test_transcribe_bytes_decodes_and_returns_model_applied(processor, monkeypatch):
    import asr.processor as p
    # stub 解码：返回 1s 16kHz 单声道静音
    monkeypatch.setattr(p, "_decode_audio",
                        lambda raw: (np.zeros(16000, dtype=np.int16), 16000))
    result = processor.transcribe_bytes(b"fake-mp3", preprocess="auto",
                                        source="web", keep=False)
    assert result["text"] == "你好世界。"
    assert result["model_applied"] == "standard"
```

- [ ] **步骤 2：运行测试并确认其失败**

运行：`pytest tests/test_processor.py -v`
预期：FAIL，提示 `ModuleNotFoundError: No module named 'asr.processor'`

- [ ] **步骤 3：编写最小实现**

新建 `asr/processor.py`：

```python
"""统一音频处理器 AudioProcessor

目标架构核心组件：实时与文件两条路径最终都汇聚到 transcribe()。
内部流水线：标准化 → 降噪 → [增强级] → Paraformer 非流式识别 → 标点恢复。
本文件为逐步实现版——当前实现标准化 + Paraformer + 标点（降噪/增强后续任务接入）。
"""
import logging
import threading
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
        pcm, sr = sf.read(io.BytesIO(raw), dtype="int16")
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

    def __init__(self, model_dir: str, punct_model_path: Optional[str] = None):
        self._denoiser = None  # 任务 3 接入 OfflineSpeechDenoiser
        self._recognizer = self._create_recognizer()
        self._punct = self._create_punct(punct_model_path)
        self._transcribe_lock = threading.Lock()

    def _create_recognizer(self):
        import sherpa_onnx
        model_dir = self._resolve_model_dir()
        return sherpa_onnx.OfflineRecognizer.from_paraformer(
            paraformer=sherpa_onnx.OfflineParaformerModelConfig(model=str(model_dir)),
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

    def add_punctuation(self, text: str) -> str:
        if not text or self._punct is None:
            return text
        try:
            return self._punct.add_punctuation(text)
        except Exception as e:
            logger.warning("标点恢复失败，返回原文: %s", e)
            return text

    def transcribe(self, pcm: np.ndarray, sr: int, enhanced: bool = False,
                   normalize: bool = True) -> dict:
        """统一识别入口（本阶段实现标准化+ASR+标点，降噪/增强后续接入）"""
        duration = len(pcm) / sr if sr else 0.0
        # ① 标准化
        preprocess_applied = "none"
        if normalize:
            pcm, sr = _normalize_pcm(pcm, sr)
            preprocess_applied = "l0"
        # ② 降噪（暂未接入，_denoiser 为 None 时跳过）
        if self._denoiser is not None:
            try:
                pcm = self._denoiser.process(pcm)
            except Exception as e:
                logger.warning("降噪跳过: %s", e)
        # ③ 增强级（暂未接入，后续任务实现 enhanced 分支）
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

    def _recognize(self, pcm: np.ndarray) -> str:
        stream = self._recognizer.create_stream()
        stream.accept_waveform(16000, pcm.astype(np.float32))
        self._recognizer.decode_stream(stream)
        result = self._recognizer.get_result(stream)
        return result.strip() if isinstance(result, str) else result.text.strip()

    def transcribe_bytes(self, raw: bytes, preprocess: str = "auto",
                         source: str = "web", keep: bool = False,
                         original_name: str = "unknown",
                         model: str = "auto") -> dict:
        with self._transcribe_lock:
            pcm, sr = _decode_audio(raw)
            # model 参数驱动增强决策：本任务阶段 ROUTER 未接入，
            # 先按 model 直判（任务 11 替换为 router.route）
            enhanced = (model == "enhanced")
            result = self.transcribe(pcm, sr, enhanced=enhanced,
                                     normalize=(preprocess != "none"))
            result["model_applied"] = "enhanced" if enhanced else "standard"
            if keep:
                from asr.uploads import save_upload
                save_upload(raw, source, original_name)
            return result
```

- [ ] **步骤 4：运行测试并确认其通过**

运行：`pytest tests/test_processor.py -v`
预期：PASS（3 passed，因 stub 替换了模型构造）

- [ ] **步骤 5：提交**

```bash
git add asr/processor.py tests/test_processor.py
git commit -m "feat: add AudioProcessor core (normalize + paraformer + punct)"
```

---

### 任务 3：AudioProcessor 接入 GTCRN 降噪（② 步骤）

**文件：**
- 修改：`asr/processor.py`

**接口：**
- 依赖输入：任务 2 的 `AudioProcessor.__init__`/`transcribe`
- 对外产出：`AudioProcessor.__init__(model_dir, denoiser_model: Optional[str] = None, punct_model_path=None)`；`transcribe()` ② 步骤实际执行 OfflineSpeechDenoiser 整段降噪；`_denoiser` 初始化失败降级为 None。

**背景：** 接入唯一降噪方式 OfflineSpeechDenoiser（GTCRN，`models/denoiser-gtcrn/model.onnx`）。模型缺失时 `_denoiser=None` 降级跳过（transcribe 已有跳过逻辑）。

- [ ] **步骤 1：编写失败的测试**

在 `tests/test_processor.py` 追加：

```python
def test_denoiser_init_failure_degrades_to_none(processor_factory, monkeypatch):
    """GTCRN 模型缺失时 _denoiser 应为 None（降级），transcribe 不崩溃"""
    import asr.processor as p

    class FakeRecognizer:
        def create_stream(self): return object()
        def decode_stream(self, s): pass
        def get_result(self, s): return "测试"

    monkeypatch.setattr(p, "_create_recognizer", lambda self: FakeRecognizer())
    monkeypatch.setattr(p, "_create_punct", lambda self: None)
    # 模拟 denoiser 加载抛异常
    def boom(self):
        raise RuntimeError("denoiser model missing")
    monkeypatch.setattr(p.AudioProcessor, "_create_denoiser", boom)
    ap = p.AudioProcessor(model_dir="models/paraformer-zh",
                          denoiser_model="models/denoiser-gtcrn/model.onnx")
    assert ap._denoiser is None
    result = ap.transcribe(np.zeros(1600, dtype=np.int16), 16000)
    assert result["text"] == "测试"
```

- [ ] **步骤 2：运行测试并确认其失败**

运行：`pytest tests/test_processor.py::test_denoiser_init_failure_degrades_to_none -v`
预期：FAIL，提示 `AttributeError: 'AudioProcessor' object has no attribute '_create_denoiser'`

- [ ] **步骤 3：编写最小实现**

在 `asr/processor.py` 中：

```python
# __init__ 签名改为：
def __init__(self, model_dir: str, denoiser_model: Optional[str] = None,
             punct_model_path: Optional[str] = None):
    self._denoiser = self._create_denoiser(denoiser_model)
    ...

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
                    model=str(path))))
    except Exception as e:
        logger.warning("降噪模型加载失败，降噪跳过: %s", e)
        return None
```

`transcribe()` 中 ② 步骤已有 `if self._denoiser is not None: pcm = self._denoiser.process(pcm)` 逻辑（任务 2 已写），无需再改。

- [ ] **步骤 4：运行测试并确认其通过**

运行：`pytest tests/test_processor.py -v`
预期：PASS（4 passed）

- [ ] **步骤 5：提交**

```bash
git add asr/processor.py tests/test_processor.py
git commit -m "feat: wire GTCRN denoiser into AudioProcessor with graceful degradation"
```

---

### 任务 4：增强级预处理 enhanced_preprocess（BPF + MEDFILT）

> 注（2026-08-25 核对）：本任务所服务的增强链路场景已由「FM 广播」扩展为「FM / 中波 AM（解调后音频）」（§3.7）——BPF 300Hz–3.4kHz + MEDFILT 参数对两者均适用，本任务实现无需变更，但场景表述与验收口径以技术设计 §3.7 为准。

**文件：**
- 修改：`asr/preprocess.py`（删除 noisereduce 相关 L1，新增增强级）

**接口：**
- 依赖输入：无（独立函数）
- 对外产出：`asr/preprocess.py::enhanced_preprocess(pcm: np.ndarray, sr: int) -> np.ndarray`（对 16kHz 单声道 PCM 执行 BPF→MEDFILT，返回处理后 PCM）；`estimate_snr_db(pcm: np.ndarray, sr: int) -> float`（供任务 6 的 AudioRouter 使用）

**背景：** 目标架构中 L0 已并入 AudioProcessor 标准化，preprocess.py 仅保留增强级。`enhanced_preprocess` 输入必须是 16kHz 单声道（AudioProcessor 标准化后），参数与采样率强耦合（firwin 需传 fs、medfilt 窗口按 16kHz 设计）。

- [ ] **步骤 1：编写失败的测试**

新建 `tests/test_enhanced_preprocess.py`：

```python
"""增强级预处理测试：BPF + MEDFILT"""
import numpy as np
import pytest

from asr.preprocess import enhanced_preprocess, estimate_snr_db


def test_enhanced_preprocess_preserves_length_and_mono():
    pcm = (np.random.randn(16000) * 1000).astype(np.int16)  # 1s @16kHz 单声道
    out = enhanced_preprocess(pcm, 16000)
    assert out.shape == pcm.shape
    assert out.dtype == pcm.dtype


def test_enhanced_preprocess_rejects_non_16k():
    pcm = np.zeros(8000, dtype=np.int16)
    with pytest.raises(ValueError):
        enhanced_preprocess(pcm, 8000)  # 非 16kHz 拒绝（防参数错位）


def test_enhanced_preprocess_rejects_stereo():
    pcm = np.zeros((1600, 2), dtype=np.int16)
    with pytest.raises(ValueError):
        enhanced_preprocess(pcm, 16000)  # 非单声道拒绝


def test_estimate_snr_db_clean_audio_high():
    # 前 0.5s 静音 + 后 0.5s 高能量信号 → SNR 应较高
    pcm = np.zeros(16000, dtype=np.float32)
    pcm[8000:] = 0.5
    snr = estimate_snr_db(pcm, 16000)
    assert snr > 10


def test_estimate_snr_db_noisy_low():
    # 全程均匀噪声 → SNR 应较低
    rng = np.random.default_rng(0)
    pcm = (rng.standard_normal(16000) * 0.1).astype(np.float32)
    snr = estimate_snr_db(pcm, 16000)
    assert snr < 10
```

- [ ] **步骤 2：运行测试并确认其失败**

运行：`pytest tests/test_enhanced_preprocess.py -v`
预期：FAIL，提示 `ImportError: cannot import name 'enhanced_preprocess'`

- [ ] **步骤 3：编写最小实现**

修改 `asr/preprocess.py`——删除 `_apply_l1`/`_do_noise_reduce`/`_estimate_noise_ratio`（noisereduce 相关），新增：

```python
"""增强级预处理：带通滤波 + 脉冲噪声抑制

输入必须是 16kHz 单声道 PCM（由 AudioProcessor 标准化步骤保证）。
若在标准化之前执行，滤波器参数会因采样率错位而失效（见技术设计 §3.7）。
"""
import numpy as np
from scipy import signal


def enhanced_preprocess(pcm: np.ndarray, sr: int) -> np.ndarray:
    """增强级处理：BPF → MEDFILT（输入须为 16kHz 单声道）"""
    if sr != 16000:
        raise ValueError(f"enhanced_preprocess 要求 16kHz，收到 {sr}（防滤波器参数错位）")
    if pcm.ndim > 1:
        raise ValueError("enhanced_preprocess 要求单声道")
    # 1. 带通滤波：300Hz-3.4kHz FIR（按 16kHz 采样率设计）
    bpf = signal.firwin(101, [300, 3400], fs=16000, pass_zero=False)
    filtered = signal.lfilter(bpf, 1.0, pcm.astype(np.float64))
    # 2. 脉冲噪声抑制：中值滤波（窗口 5，约 0.31ms @16kHz）
    filtered = signal.medfilt(filtered, kernel_size=5)
    return np.clip(filtered, -32768, 32767).astype(np.int16)


def estimate_snr_db(pcm: np.ndarray, sr: int) -> float:
    """估算信噪比（dB）：前 0.5s 作噪声基底，能量相减"""
    if len(pcm) == 0:
        return float("inf")
    x = pcm.astype(np.float32)
    if x.dtype == np.float32 and (abs(x.max()) <= 1.0 if x.size else True):
        pass  # 已是 [-1,1]
    else:
        x = x / 32768.0
    noise_len = min(int(0.5 * sr), len(x) // 4)
    if noise_len < 160:
        return 0.0
    noise_rms = float(np.sqrt(np.mean(x[:noise_len] ** 2))) + 1e-9
    total_rms = float(np.sqrt(np.mean(x ** 2))) + 1e-9
    signal_rms = float(np.sqrt(max(total_rms ** 2 - noise_rms ** 2, 1e-9)))
    return 20.0 * np.log10(signal_rms / noise_rms)
```

- [ ] **步骤 4：运行测试并确认其通过**

运行：`pytest tests/test_enhanced_preprocess.py -v`
预期：PASS（5 passed）

- [ ] **步骤 5：提交**

```bash
git add asr/preprocess.py tests/test_enhanced_preprocess.py
git commit -m "feat: add enhanced preprocess (BPF+MEDFILT) and SNR estimator"
```

---

### 任务 5：AudioProcessor 接入增强级（③ 步骤）

**文件：**
- 修改：`asr/processor.py`

**接口：**
- 依赖输入：任务 4 的 `asr/preprocess.py::enhanced_preprocess`；任务 2 的 `transcribe(enhanced=...)` 签名
- 对外产出：`transcribe(enhanced=True)` 时在降噪后执行 `enhanced_preprocess`；`preprocess_applied` 在增强级实际执行后改为 `"l0+enhanced"`，scipy 缺失降级时保持 `"l0"`

**背景：** 增强级是 AudioProcessor 内部 ③ 步骤，输入必须是标准化后（且降噪后）的 16kHz 单声道 PCM。`preprocess_applied` 回填唯一权威在 transcribe 内部。

- [ ] **步骤 1：编写失败的测试**

在 `tests/test_processor.py` 追加：

```python
def test_transcribe_enhanced_applies_bpf_medfilt(processor_factory, monkeypatch):
    import asr.processor as p
    from asr.preprocess import enhanced_preprocess
    calls = []

    def spy(pcm, sr):
        calls.append(pcm)
        return enhanced_preprocess(pcm, sr)
    monkeypatch.setattr(p, "_import_enhanced", lambda: spy)

    # 用简单 stub recognizer + 关闭降噪
    class FakeRec:
        def create_stream(self): return object()
        def decode_stream(self, s): pass
        def get_result(self, s): return "增强测试"
    monkeypatch.setattr(p, "_create_recognizer", lambda self: FakeRec())
    monkeypatch.setattr(p, "_create_punct", lambda self: None)
    ap = p.AudioProcessor(model_dir="models/paraformer-zh")
    result = ap.transcribe(np.zeros(16000, dtype=np.int16), 16000, enhanced=True)
    assert result["preprocess_applied"] == "l0+enhanced"
    assert len(calls) == 1
```

- [ ] **步骤 2：运行测试并确认其失败**

运行：`pytest tests/test_processor.py::test_transcribe_enhanced_applies_bpf_medfilt -v`
预期：FAIL，`preprocess_applied` 仍为 `"l0"`（增强级未接入）

- [ ] **步骤 3：编写最小实现**

修改 `asr/processor.py`：

```python
def _import_enhanced(self):
    """延迟导入增强级（scipy 缺失时返回 None，调用方降级）"""
    try:
        from asr.preprocess import enhanced_preprocess
        return enhanced_preprocess
    except ImportError:
        logger.warning("scipy 不可用，增强级降级跳过")
        return None
```

`transcribe()` 中 ③ 步骤替换为：

```python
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
```

- [ ] **步骤 4：运行测试并确认其通过**

运行：`pytest tests/test_processor.py -v`
预期：PASS

- [ ] **步骤 5：提交**

```bash
git add asr/processor.py tests/test_processor.py
git commit -m "feat: wire enhanced preprocess (BPF+MEDFILT) into AudioProcessor"
```

---

### 任务 6：AudioRouter（来源识别 + model 决策 + SNR 分析）

> 注（2026-08-25 核对）：最新设计 `AudioRouter.__init__` 签名含 `default_model="auto"` 参数（§3.8.1），model 参数非法时应回退 `default_model`（默认 auto）而非写死回退 `"auto"`；本任务接口与实现均缺 `default_model`，以技术设计 §3.8 为准。

**文件：**
- 新建：`asr/router.py`

**接口：**
- 依赖输入：任务 4 的 `asr/preprocess.py::estimate_snr_db`
- 对外产出：
  - `asr/router.py::RoutingResult`（dataclass：`chain: str`（"realtime"/"standard"/"enhanced"）、`model_applied: str`（"standard"/"enhanced"）、`enhanced: bool`）
  - `AudioRouter.__init__(snr_threshold: float = 15.0, snr_analysis_enabled: bool = True)`
  - `AudioRouter.route(source: str, model: str = "auto", pcm: Optional[np.ndarray] = None) -> RoutingResult`

**背景：** ROUTER 只做决策不处理音频。mic 恒为实时链（enhanced=False）；file 按 model 参数决策（standard/enhanced），auto 模式用 SNR 分析（输入为解码后原始 PCM）。

- [ ] **步骤 1：编写失败的测试**

新建 `tests/test_router.py`：

```python
"""AudioRouter 路由决策测试"""
import numpy as np
import pytest

from asr.router import AudioRouter, RoutingResult


def test_mic_always_realtime():
    router = AudioRouter()
    r = router.route(source="mic", model="enhanced")  # mic 忽略 model
    assert r.enhanced is False
    assert r.model_applied == "standard"


def test_file_standard():
    router = AudioRouter()
    r = router.route(source="file", model="standard")
    assert r.enhanced is False
    assert r.model_applied == "standard"


def test_file_enhanced_forced():
    router = AudioRouter()
    r = router.route(source="file", model="enhanced")
    assert r.enhanced is True
    assert r.model_applied == "enhanced"


def test_file_auto_low_snr_chooses_enhanced(monkeypatch):
    router = AudioRouter(snr_threshold=15.0)
    # SNR 分析返回低值（高噪声）→ 增强链路
    monkeypatch.setattr("asr.router.estimate_snr_db", lambda pcm, sr: 5.0)
    r = router.route(source="file", model="auto", pcm=np.zeros(1600, dtype=np.int16))
    assert r.enhanced is True


def test_file_auto_high_snr_chooses_standard(monkeypatch):
    router = AudioRouter(snr_threshold=15.0)
    monkeypatch.setattr("asr.router.estimate_snr_db", lambda pcm, sr: 25.0)
    r = router.route(source="file", model="auto", pcm=np.zeros(1600, dtype=np.int16))
    assert r.enhanced is False


def test_invalid_model_falls_back_to_auto(monkeypatch):
    router = AudioRouter()
    monkeypatch.setattr("asr.router.estimate_snr_db", lambda pcm, sr: 25.0)
    r = router.route(source="file", model="bogus", pcm=np.zeros(1600, dtype=np.int16))
    assert r.model_applied == "standard"  # 回退 auto → 高 SNR → standard


def test_snr_failure_falls_back_to_standard(monkeypatch):
    router = AudioRouter()
    def boom(pcm, sr):
        raise ValueError("pcm empty")
    monkeypatch.setattr("asr.router.estimate_snr_db", boom)
    r = router.route(source="file", model="auto", pcm=None)
    assert r.enhanced is False
```

- [ ] **步骤 2：运行测试并确认其失败**

运行：`pytest tests/test_router.py -v`
预期：FAIL，提示 `ModuleNotFoundError: No module named 'asr.router'`

- [ ] **步骤 3：编写最小实现**

新建 `asr/router.py`：

```python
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


class AudioRouter:
    def __init__(self, snr_threshold: float = 15.0,
                 snr_analysis_enabled: bool = True):
        self._snr_threshold = snr_threshold
        self._snr_analysis_enabled = snr_analysis_enabled

    def route(self, source: str, model: str = "auto",
              pcm: Optional[np.ndarray] = None) -> RoutingResult:
        if source == "mic":
            return RoutingResult(chain="realtime", enhanced=False,
                                 model_applied="standard")
        # source == "file"
        if model not in VALID_MODELS:
            logger.warning("model 参数非法 %r，回退 auto", model)
            model = "auto"
        if model == "standard":
            return RoutingResult(chain="standard", enhanced=False,
                                 model_applied="standard")
        if model == "enhanced":
            return RoutingResult(chain="enhanced", enhanced=True,
                                 model_applied="enhanced")
        # auto：SNR 分析（输入为解码后原始 PCM）
        if not self._snr_analysis_enabled or pcm is None or len(pcm) == 0:
            logger.warning("SNR 分析不可用，回退标准链路")
            return RoutingResult(chain="standard", enhanced=False,
                                 model_applied="standard")
        try:
            snr_db = estimate_snr_db(pcm, 16000)
        except Exception as e:
            logger.warning("SNR 分析失败，回退标准链路: %s", e)
            return RoutingResult(chain="standard", enhanced=False,
                                 model_applied="standard")
        if snr_db < self._snr_threshold:
            return RoutingResult(chain="enhanced", enhanced=True,
                                 model_applied="enhanced")
        return RoutingResult(chain="standard", enhanced=False,
                             model_applied="standard")
```

- [ ] **步骤 4：运行测试并确认其通过**

运行：`pytest tests/test_router.py -v`
预期：PASS（6 passed）

- [ ] **步骤 5：提交**

```bash
git add asr/router.py tests/test_router.py
git commit -m "feat: add AudioRouter with SNR-based chain selection"
```

---

### 任务 7：VAD 模块（SileroVAD 封装 + 上层判停计时）

**文件：**
- 新建：`vad/__init__.py`
- 修改：`main.py`

**接口：**
- 依赖输入：无（独立模块）
- 对外产出：`vad/__init__.py::VADDetector` 类——`__init__(model_path: str, sample_rate: int = 16000, threshold: float = 0.5)`、`process(frame: np.ndarray) -> bool`（返回 is_voice 布尔）、`reset() -> None`；`vad/__init__.py::create_vad(model_path) -> VADDetector`（失败时返回 None 供降级）

**背景：** SileroVAD 只输出逐帧概率，判停（静音≥2s、展示≥0.8s、超时15s）在上层 main.py 计时器。`vad/` 模块只封装"逐帧打分 → is_voice 布尔"。

- [ ] **步骤 1：编写失败的测试**

新建 `tests/test_vad.py`：

```python
"""VAD 封装测试：逐帧打分 → is_voice 布尔；模型缺失降级"""
import numpy as np
import pytest


def test_create_vad_missing_model_returns_none(monkeypatch):
    import vad
    monkeypatch.setattr(vad, "_load_silero", lambda path: (_ for _ in ()).throw(RuntimeError("no model")))
    assert vad.create_vad("models/vad/does_not_exist.onnx") is None


def test_vad_process_returns_bool():
    import vad
    class FakeSilero:
        def __init__(self):
            self.val = 0.8
        def process(self, samples):
            return self.val
    class FakeVAD:
        def __init__(self):
            self.silero = FakeSilero()
    v = vad.VADDetector.__new__(vad.VADDetector)
    v._vad = FakeVAD()
    v._threshold = 0.5
    assert v.process(np.zeros(1280, dtype=np.float32)) is True
    v._vad.silero.val = 0.2
    assert v.process(np.zeros(1280, dtype=np.float32)) is False
```

- [ ] **步骤 2：运行测试并确认其失败**

运行：`pytest tests/test_vad.py -v`
预期：FAIL，提示 `ModuleNotFoundError: No module named 'vad'`

- [ ] **步骤 3：编写最小实现**

新建 `vad/__init__.py`：

```python
"""VAD 模块：SileroVAD 封装（逐帧打分 → is_voice 布尔）

判停逻辑（静音≥2s、最短展示≥0.8s、15s 超时）在 main.py 上层实现，
本模块只负责"这一帧有没有人声"。
"""
import logging
from typing import Optional

import numpy as np

logger = logging.getLogger("vad")


def _load_silero(model_path: str):
    """加载 sherpa-onnx SileroVad；失败抛异常（由 create_vad 捕获降级）"""
    import sherpa_onnx
    return sherpa_onnx.SileroVad(
        sherpa_onnx.SileroVadModelConfig(
            silero_vad=sherpa_onnx.SileroVadModelConfig(
                model=model_path,
                threshold=0.5,
                min_silence_duration=0.5,
                min_speech_duration=0.25,
                max_speech_duration=20.0,
                window_size=512,
                sample_rate=16000,
            ),
            num_threads=1,
            provider="cpu",
        ))


class VADDetector:
    """SileroVAD 封装：process(frame) -> is_voice 布尔"""

    def __init__(self, model_path: str, sample_rate: int = 16000,
                 threshold: float = 0.5):
        self._threshold = threshold
        self._sample_rate = sample_rate
        self._vad = _load_silero(model_path)
        logger.info("VAD 初始化完成: %s", model_path)

    def process(self, frame: np.ndarray) -> bool:
        """输入固定数值归一后的 float32 帧 → 是否有人声"""
        samples = frame.astype(np.float32) if frame.dtype != np.float32 else frame
        if samples.dtype == np.float32 and samples.size and abs(samples.max()) > 1.0:
            samples = samples / 32768.0
        prob = self._vad.process(samples)
        return prob >= self._threshold

    def reset(self):
        """重置内部状态（可选）"""
        pass


def create_vad(model_path: str) -> Optional[VADDetector]:
    """创建 VAD；模型缺失/加载失败返回 None（上层降级回能量检测）"""
    try:
        return VADDetector(model_path)
    except Exception as e:
        logger.warning("VAD 加载失败，降级回能量检测: %s", e)
        return None
```

- [ ] **步骤 4：运行测试并确认其通过**

运行：`pytest tests/test_vad.py -v`
预期：PASS

- [ ] **步骤 5：提交**

```bash
git add vad/__init__.py tests/test_vad.py
git commit -m "feat: add VAD detector wrapper (SileroVAD frame scoring)"
```

---

### 任务 8：main.py 集成——VAD 判停替代能量检测 + 15s 超时

> 注（2026-08-25 核对）：本任务将 15s 超时与 2s 静音回落硬编码为代码常量，最新设计 §5/§7 P1 要求 `MAX_LISTENING_SECONDS`/`SILENCE_FALLBACK_SECONDS` 改为读取配置 `wake_word.max_listening_seconds`/`wake_word.silence_fallback_seconds`（连同 `wake_word.cooldown_seconds`、`buffer.pre_trigger_seconds` 共 4 项设置页可配置参数），以技术设计 §5 为准。

**文件：**
- 修改：`main.py`

**接口：**
- 依赖输入：任务 7 的 `vad/__init__.py::VADDetector/create_vad`
- 对外产出：`WakeFlowListener._vad: Optional[VADDetector]`；`_is_voice_frame(frame) -> bool` 改用 VAD（VAD 为 None 时回退能量检测）；`MAX_LISTENING_SECONDS = 15.0`；主循环 listening 分支抽为 `_process_listening_frame(frame) -> None`（内部 VAD 驱动静音计时）

**背景：** 用 VAD 替代能量检测，但保留 `_silence_start_time` 计时器框架。VAD 缺失时降级回能量检测（§8 降级哲学）。

- [ ] **步骤 1：编写失败的测试**

在 `tests/test_listen_state.py` 追加或新建 `tests/test_vad_integration.py`：

```python
"""主循环 VAD 判停集成测试（用 stub VAD 驱动，不依赖真实模型）"""
import queue
import time
from pathlib import Path

import numpy as np

import main as main_mod


def _make_listener(tmp_path, monkeypatch):
    """构造 WakeFlowListener，替换 VAD 与各模块为 stub"""
    monkeypatch.setattr(main_mod.WakeFlowListener, "_init_modules",
                        lambda self: None)
    monkeypatch.setattr(main_mod.WakeFlowListener, "_init_asr",
                        lambda self: None)
    monkeypatch.setattr(main_mod.WakeFlowListener, "_init_uploads_cleanup",
                        lambda self: None)
    listener = main_mod.WakeFlowListener()
    listener._running = True
    return listener


def test_vad_silence_triggers_fallback(monkeypatch):
    """VAD 连续静音 ≥2s 且展示 ≥0.8s → 回落 idle 并 finalize"""
    import main as main_mod

    class FakeVAD:
        def __init__(self):
            self.voice = False
        def process(self, frame):
            return self.voice

    listener = _make_listener(None, monkeypatch)
    listener._listen_state = "listening"
    listener._listening_start_time = time.time() - 3.0  # 已展示 3s
    listener._vad = FakeVAD()  # 默认静音
    finalized = []
    monkeypatch.setattr(listener, "_finalize_listening",
                        lambda: finalized.append(True))
    # 连续喂 26 帧（约 2.08s）静音帧
    frame = np.zeros(1280, dtype=np.int16)
    for _ in range(26):
        listener._process_listening_frame(frame)
    assert listener._listen_state == "idle"
    assert finalized
```

- [ ] **步骤 2：运行测试并确认其失败**

运行：`pytest tests/test_vad_integration.py -v`
预期：FAIL，`AttributeError: 'WakeFlowListener' object has no attribute '_vad'`

- [ ] **步骤 3：编写最小实现**

修改 `main.py`：

```python
# 常量：15s 绝对超时（原 30s）
MAX_LISTENING_SECONDS = 15.0

# __init__ 中新增：
self._vad = None  # VADDetector 或 None（None 时回退能量检测）

# _init_modules 中新增 VAD 初始化：
from vad import create_vad
vad_model = cfg.get("sherpa", {}).get("asr", {}).get("vad_model")
self._vad = create_vad(vad_model) if vad_model else None

# 原能量检测方法 _is_voice_frame 改名为 _energy_is_voice（实现不变）：
def _energy_is_voice(self, frame):
    """轻量能量检测（原 _is_voice_frame 逻辑，VAD 缺失时回退）"""
    rms = float(np.sqrt(np.mean(frame.astype(np.float32) ** 2)))
    if self._noise_floor is not None:
        threshold = max(self._noise_floor * NOISE_FLOOR_FACTOR,
                        VOICE_RMS_THRESHOLD_FLOOR)
    else:
        threshold = VOICE_RMS_THRESHOLD
    return rms > threshold

# 新 _is_voice_frame：VAD 优先，缺失时回退能量检测
def _is_voice_frame(self, frame):
    if self._vad is not None:
        try:
            samples = frame.astype(np.float32) / 32768.0
            return self._vad.process(samples)
        except Exception as e:
            logger.warning("VAD 判定失败，降级回能量检测: %s", e)
            self._vad = None
    return self._energy_is_voice(frame)

# 主循环 listening 分支抽为方法（VAD 驱动静音计时，原逻辑保留）：
def _process_listening_frame(self, frame):
    """处理 listening 状态下的一帧：VAD 判停 + 静音计时（主循环调用）"""
    is_voice = self._is_voice_frame(frame)

    if is_voice:
        self._silence_start_time = None
    else:
        if self._silence_start_time is None:
            self._silence_start_time = time.time()
        elapsed_silence = time.time() - self._silence_start_time
        elapsed_display = time.time() - self._listening_start_time
        if elapsed_silence >= SILENCE_FALLBACK_SECONDS \
           and elapsed_display >= LISTENING_MIN_DISPLAY_SECONDS:
            self._fallback_to_idle()

    # 绝对超时兜底（15s）
    if self._listen_state == "listening" and self._listening_start_time is not None:
        if time.time() - self._listening_start_time >= MAX_LISTENING_SECONDS:
            logger.warning("聆听超时 %.0fs，强制回落 idle", MAX_LISTENING_SECONDS)
            self._fallback_to_idle()

# 主循环中 listening 分支替换为：
if self._listen_state == "listening":
    self._process_listening_frame(frame)
```

> 注：任务 9 会把 `_finalize_listening` 改为后台线程提交，本任务先保留现有 `_fallback_to_idle` → `_finalize_listening` 调用链（同步），任务 9 再改。

**方案 B 冷却修正（本任务一并落地）**：现行 `_fallback_to_idle()` 已调用 `detector.reset()`，需**补充 `detector.reset_cooldown()`**——冷却起点重置为回落时刻，回落后 3s 内忽略唤醒命中（防重复/防残留），3s 后可再唤醒。修改 `_fallback_to_idle`：

```python
def _fallback_to_idle(self):
    self._finalize_listening()
    self._set_listen_state("idle")
    self._silence_start_time = None
    self._listening_start_time = None
    if self._detector is not None:
        try:
            self._detector.reset()
            self._detector.reset_cooldown()   # ← 方案 B：冷却起点=回落时刻
        except Exception as e:
            logger.warning("回落时 KWS 重置失败: %s", e)
```

- [ ] **步骤 4：运行测试并确认其通过**

运行：`pytest tests/test_vad_integration.py -v`
预期：PASS

- [ ] **步骤 5：提交**

```bash
git add main.py tests/test_vad_integration.py
git commit -m "feat: VAD-driven silence fallback in main loop, 30s→15s timeout"
```

---

### 任务 9：main.py 集成——转写提交后台线程（主循环不阻塞）

> 注（2026-08-25 核对）：本任务未落实最新设计 §3.2 缓冲生命周期五步——判停提交后台后需**立即清空整段缓冲**、转写期间**忽略再次判停**（单轮语义：一次唤醒只转写一段）、回落 idle 时**清空转写期间累积的残留缓冲**；本任务步骤仅含"取整段缓冲提交"，以上述 §3.2 为准。

**文件：**
- 修改：`main.py`

**接口：**
- 依赖输入：任务 2 的 `AudioProcessor`（由 main.py 持有）
- 对外产出：`WakeFlowListener._transcribe_executor: ThreadPoolExecutor`；`_submit_realtime_transcribe(pcm, wake_word) -> None`（提交后台执行，回调广播 final_text + 回落 idle）

**背景：** 目标架构要求主循环不阻塞——VAD 判停后把整段 PCM 提交后台线程执行 `transcribe()`，立即继续下一帧。`_finalize_listening` 改为提交任务而非同步执行。

- [ ] **步骤 1：编写失败的测试**

在 `tests/test_vad_integration.py` 追加：

```python
def test_finalize_submits_to_background_thread(monkeypatch):
    """_finalize_listening 应提交后台线程而非同步阻塞"""
    import main as main_mod
    listener = _make_listener(None, monkeypatch)
    submitted = []
    class FakeExecutor:
        def submit(self, fn, *args, **kwargs):
            submitted.append(fn)
    listener._transcribe_executor = FakeExecutor()
    listener._asr_stream = None  # 无需真实 stream
    listener._finalize_listening()
    assert submitted  # 转写被提交而非同步执行
```

- [ ] **步骤 2：运行测试并确认其失败**

运行：`pytest tests/test_vad_integration.py::test_finalize_submits_to_background_thread -v`
预期：FAIL（当前 `_finalize_listening` 同步执行）

- [ ] **步骤 3：编写最小实现**

修改 `main.py`：

```python
import concurrent.futures

# __init__ 中：
self._transcribe_executor = concurrent.futures.ThreadPoolExecutor(
    max_workers=1, thread_name_prefix="transcribe")

# _finalize_listening 改造为提交后台任务：
def _finalize_listening(self):
    """VAD 判停后：提交整段 PCM 到后台线程识别（主循环不阻塞）"""
    pcm = self._get_buffered_pcm()  # 取整段缓冲（含唤醒前 3s）
    if pcm is None or len(pcm) == 0:
        self._set_listen_state("idle")
        return
    self._transcribe_executor.submit(self._run_transcribe_task, pcm)

def _run_transcribe_task(self, pcm):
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
        # 关联最近唤醒记录
        if self._detection_history:
            self._detection_history[-1]["text"] = text
    except Exception as e:
        logger.warning("后台转写失败: %s", e)
    finally:
        self._set_listen_state("idle")
        self._silence_start_time = None
        self._listening_start_time = None
        if self._detector is not None:
            try:
                self._detector.reset()
            except Exception:
                pass
```

> 注：`_audio_processor` 在任务 10 注入；本任务先定义调用契约，测试用 stub。

- [ ] **步骤 4：运行测试并确认其通过**

运行：`pytest tests/test_vad_integration.py -v`
预期：PASS

- [ ] **步骤 5：提交**

```bash
git add main.py tests/test_vad_integration.py
git commit -m "feat: run realtime transcribe on background thread, main loop non-blocking"
```

---

### 任务 10：main.py 注入 AudioProcessor + AudioRouter（替换 ASREngine）

> 注（2026-08-25 核对）：本任务构造 AudioRouter 时未传且未读取 `default_model`（最新设计 §3.8.1 签名含 `default_model="auto"`，对应配置 `sherpa.audio_router.default_model`，见 §5），以技术设计 §3.8 为准。

**文件：**
- 修改：`main.py`
- 删除：`asr/offline.py`（OfflineASR 中间层）

**接口：**
- 依赖输入：任务 2/3/5 的 `AudioProcessor`、任务 6 的 `AudioRouter`
- 对外产出：`WakeFlowListener._audio_processor: AudioProcessor`、`_router: AudioRouter`；`_init_asr` 改为 `_init_audio_processor`（AudioProcessor + AudioRouter 一起初始化）；web/server.py 注入对象改为 AudioProcessor

**背景：** 删除 OfflineASR 中间层，web/server.py 直接注入 AudioProcessor。`self._asr` 替换为 `self._audio_processor`。

- [ ] **步骤 1：编写失败的测试**

更新 `tests/conftest.py` 或相关 fixture，确保 `_init_audio_processor` 被 stub。在 `tests/test_vad_integration.py` 追加：

```python
def test_init_audio_processor_sets_attributes(tmp_path, monkeypatch):
    """_init_audio_processor 应设置 _audio_processor 与 _router"""
    import main as main_mod
    listener = _make_listener(None, monkeypatch)
    monkeypatch.setattr(listener, "_web_server", None)
    # 用假对象
    class FakeAP: pass
    class FakeRouter: pass
    monkeypatch.setattr(main_mod, "AudioProcessor", lambda **kw: FakeAP())
    monkeypatch.setattr(main_mod, "AudioRouter", lambda **kw: FakeRouter())
    listener._init_audio_processor()
    assert isinstance(listener._audio_processor, FakeAP)
    assert isinstance(listener._router, FakeRouter)
```

- [ ] **步骤 2：运行测试并确认其失败**

运行：`pytest tests/test_vad_integration.py::test_init_audio_processor_sets_attributes -v`
预期：FAIL，`AttributeError: _init_audio_processor`

- [ ] **步骤 3：编写最小实现**

修改 `main.py`：

```python
def _init_audio_processor(self):
    """初始化 AudioProcessor + AudioRouter（替换原 _init_asr）"""
    try:
        from asr.processor import AudioProcessor
        from asr.router import AudioRouter
        cfg_asr = self.config.get("sherpa", {}).get("asr", {})
        model_dir = cfg_asr.get("model_dir", "models/paraformer-zh")
        denoiser_model = cfg_asr.get("denoiser_model")
        punct_model_path = cfg_asr.get("punctuation_model")
        ar = self.config.get("sherpa", {}).get("audio_router", {})
        router = AudioRouter(
            snr_threshold=ar.get("snr_threshold", 15.0),
            snr_analysis_enabled=ar.get("snr_analysis_enabled", True),
        )
        self._audio_processor = AudioProcessor(
            model_dir=model_dir,
            denoiser_model=denoiser_model,
            punct_model_path=punct_model_path,
            router=router,          # 传给 AP 供 transcribe_bytes 决策（任务 11 使用）
        )
        self._router = router
        logger.info("AudioProcessor + AudioRouter 初始化成功")
    except Exception as e:
        logger.warning("AudioProcessor 初始化失败（7×24 主链路优先）: %s", e)
        self._audio_processor = None
        self._router = AudioRouter()  # 路由仍可用，transcribe 时判 503

# start() 中调用 _init_audio_processor() 替代 _init_asr()
# WebServer 注入：注入对象从 OfflineASR 改为 AudioProcessor
#   web_server = WebServer(self, asr=self._audio_processor, ipc=..., port=...)
#   （web/server.py 内部全局 _asr 保持变量名，语义变为 AudioProcessor，任务 11 使用）
```

删除 `asr/offline.py`（git rm），并同步删除 `tests/` 中直接 import `asr.offline` 的测试（若有）。

- [ ] **步骤 4：运行测试并确认其通过**

运行：`pytest tests/ -v`
预期：PASS（除已知的旧测试因依赖 Zipformer 需在任务 11 更新）

- [ ] **步骤 5：提交**

```bash
git rm asr/offline.py
git add main.py tests/
git commit -m "feat: inject AudioProcessor+AudioRouter into main, remove OfflineASR layer"
```

---

### 任务 11：web/server.py——model 参数 + model_applied 回显 + ROUTER 接入

> 注（2026-08-25 核对）：本任务仅新增 `model` 参数校验，未体现 `preprocess` 校验范围收窄——最新设计 §3.5 目标架构下 `preprocess` 取值简化为 `auto`/`none`（`l0`/`l0l1` 废弃），`VALID_PREPROCESS` 需同步收窄，以技术设计 §3.5 为准。

**文件：**
- 修改：`web/server.py`

**接口：**
- 依赖输入：任务 6 的 `AudioRouter`、任务 10 的注入关系
- 对外产出：`POST /api/transcribe` 接受 `model` 参数（auto/standard/enhanced，非法 422）；处理链 `ROUTER.route(source="file", model=model, pcm=decoded_pcm)` → `audio_processor.transcribe_bytes(..., model=model)`；响应含 `model_applied`

**背景：** 需求 §3.1 契约：`model` 参数 + `model_applied` 回显。`transcribe_bytes` 需接收 model 参数并把它传给 ROUTER 决策。

- [ ] **步骤 1：编写失败的测试**

在 `tests/test_transcribe.py` 追加：

```python
async def test_transcribe_model_enhanced_returns_model_applied(client, monkeypatch):
    """model=enhanced → model_applied=enhanced"""
    # stub：替换 audio_processor 为假对象
    class FakeAP:
        def transcribe_bytes(self, raw, preprocess, source, keep,
                             original_name, model="auto"):
            return {"text": "测试", "duration": 1.0, "segments": [],
                    "preprocess_applied": "l0+enhanced",
                    "model_applied": "enhanced"}
    from web import server as ws
    ws._asr = FakeAP()
    # 构造 multipart 请求上传 wav
    wav = _make_wav_bytes(0.5)
    resp = await client.post(
        "/api/transcribe",
        files={"file": ("t.wav", wav, "audio/wav")},
        data={"model": "enhanced", "preprocess": "auto"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_applied"] == "enhanced"
    assert body["preprocess_applied"] == "l0+enhanced"


async def test_transcribe_invalid_model_returns_422(client):
    wav = _make_wav_bytes(0.5)
    resp = await client.post(
        "/api/transcribe",
        files={"file": ("t.wav", wav, "audio/wav")},
        data={"model": "bogus"})
    assert resp.status_code == 422
```

- [ ] **步骤 2：运行测试并确认其失败**

运行：`pytest tests/test_transcribe.py -v`
预期：FAIL（`model` 参数未实现 → 422 或忽略）

- [ ] **步骤 3：编写最小实现**

修改 `web/server.py`：

```python
VALID_MODEL = {"auto", "standard", "enhanced"}

# transcribe 路由新增：
model = Form("auto")
if model not in VALID_MODEL:
    raise HTTPException(status_code=422,
                        detail=f"model 取值非法: '{model}'，合法取值: {VALID_MODEL}")

# 调用处改为（注入对象已是 audio_processor）：
result = _asr.transcribe_bytes(
    raw=raw, preprocess=preprocess, source=source, keep=keep_flag,
    original_name=filename, model=model)
```

`asr/processor.py` 的 `transcribe_bytes`（任务 2 已含 `model` 参数与直判逻辑），本任务将其中的直判替换为 ROUTER 决策，并让 AudioProcessor 持有 ROUTER 引用：

```python
# asr/processor.py __init__ 增加 router 参数（任务 10 传入）：
def __init__(self, model_dir, denoiser_model=None, punct_model_path=None,
             router=None):
    self._router = router  # AudioRouter 或 None
    ...

# transcribe_bytes 中替换 enhanced 直判逻辑：
def transcribe_bytes(self, raw, preprocess="auto", source="web", keep=False,
                     original_name="unknown", model="auto"):
    with self._transcribe_lock:
        pcm, sr = _decode_audio(raw)
        if self._router is not None:
            r = self._router.route(source="file", model=model, pcm=pcm)
            enhanced, model_applied = r.enhanced, r.model_applied
        else:
            # 无 ROUTER 时回退直判（与任务 2 相同）
            enhanced = (model == "enhanced")
            model_applied = "enhanced" if enhanced else "standard"
        result = self.transcribe(pcm, sr, enhanced=enhanced,
                                 normalize=(preprocess != "none"))
        result["model_applied"] = model_applied
        if keep:
            from asr.uploads import save_upload
            save_upload(raw, source, original_name)
        return result
```

- [ ] **步骤 4：运行测试并确认其通过**

运行：`pytest tests/test_transcribe.py -v`
预期：PASS

- [ ] **步骤 5：提交**

```bash
git add web/server.py asr/processor.py tests/test_transcribe.py
git commit -m "feat: add model param + model_applied echo in /api/transcribe"
```

---

### 任务 12：删除 asr/engine.py，迁移热词逻辑清理

**文件：**
- 删除：`asr/engine.py`
- 修改：`main.py`（移除热词热更新相关：`_hotwords_pending`/`_maybe_reload_hotwords`/`request_hotwords_reload`）、`web/server.py`（`_sync_keywords_file` 中调用 `request_hotwords_reload` 处）

**接口：**
- 依赖输入：任务 1（uploads 已迁移）、任务 2/3/5（transcribe 逻辑已迁移）、任务 10（注入已切换）
- 对外产出：项目不再引用 `asr.engine`；热词逻辑移除

**背景：** 目标架构 Paraformer 不支持热词（§7 待实现表"热词热更新移除"）。engine.py 的 `_build_hotwords_file`/`reload_hotwords`/热词相关代码随删除一并移除。

- [ ] **步骤 1：检查引用**

运行：`grep -rn "asr.engine\|from asr.engine\|ASREngine\|hotwords\|热词" --include="*.py" .`
预期：列出所有待清理引用点（main.py、web/server.py、tests/）

- [ ] **步骤 2：清理引用**

- `main.py`：删除 `_hotwords_pending` 字段、`request_hotwords_reload`、`_maybe_reload_hotwords` 方法及主循环中的调用；删除 `from asr.engine import init_uploads_cleanup` → 改为 `from asr.uploads import init_uploads_cleanup`
- `web/server.py`：`_sync_keywords_file` 中删除 `request_hotwords_reload` 调用

- [ ] **步骤 3：更新受影响的测试**

搜索并更新 `tests/` 中 import `asr.engine`/`ASREngine` 的用例（改为 import `asr.processor.AudioProcessor` 或删除热词相关用例）。

- [ ] **步骤 4：删除文件并运行测试**

```bash
git rm asr/engine.py
pytest tests/ -v
```

预期：PASS（全部通过）

- [ ] **步骤 5：提交**

```bash
git add -A
git commit -m "refactor: remove asr/engine.py (Zipformer+hotwords) superseded by AudioProcessor"
```

---

### 任务 13：配置项更新（config.yaml + utils/config.py）

> 注（2026-08-25 核对）：本任务配置清单（`sherpa.asr.*` + `sherpa.audio_router.*`）与 §5 新增配置一致，但未覆盖最新设计 §5/§7 P1 的 4 项设置页可配置参数——`wake_word.max_listening_seconds`（默认 15s，5–60s）、`wake_word.silence_fallback_seconds`（默认 2.0s，0.5–5.0s）、`wake_word.cooldown_seconds`、`buffer.pre_trigger_seconds`，以及 main.py 相应常量的配置化迁移，以技术设计 §5 为准。

**文件：**
- 修改：`config.yaml`、`utils/config.py`

**接口：**
- 依赖输入：无
- 对外产出：`config.yaml` 新增 `sherpa.asr.model_dir`/`denoiser_model`/`vad_model`/`punctuation_model`、`sherpa.audio_router.default_model`/`snr_threshold`/`snr_analysis_enabled`；`DEFAULT_CONFIG` 同步补全

**背景：** §5 配置契约：新增 REQ-2.7/2.9 配置项。

- [ ] **步骤 1：修改 config.yaml**

```yaml
sherpa:
  asr:
    model_dir: models/paraformer-zh                     # AudioProcessor 使用
    denoiser_model: models/denoiser-gtcrn/model.onnx    # GTCRN 降噪（可选）
    vad_model: models/vad/silero_vad.onnx               # VAD 模型（可选）
    punctuation_model: models/punct-zh/model.onnx       # 标点（可选）
  audio_router:
    default_model: auto                                  # auto/standard/enhanced
    snr_threshold: 15
    snr_analysis_enabled: true
```

- [ ] **步骤 2：修改 utils/config.py**

`DEFAULT_CONFIG["sherpa"]["asr"]` 补 `model_dir`/`denoiser_model`/`vad_model`/`punctuation_model`（默认 None 或路径）；新增 `DEFAULT_CONFIG["sherpa"]["audio_router"] = {"default_model": "auto", "snr_threshold": 15, "snr_analysis_enabled": True}`；`_resolve_config_paths` 对新增路径做相对路径解析。

- [ ] **步骤 3：运行配置测试**

运行：`pytest tests/test_fixes.py -v`（或现有 config 相关测试）
预期：PASS

- [ ] **步骤 4：提交**

```bash
git add config.yaml utils/config.py
git commit -m "feat: add REQ-2.7/2.9 config items (denoiser/vad/audio_router)"
```

---

### 任务 14：需求文档 AC 同步 + 冒烟验证

> 注（2026-08-25 核对）：本任务将 AC-2.9.1 直接标记为已实现，但最新设计新增 §3.6.6 降噪效果评测方法——需在 `tests/` 实现 CER 对比评测（干净语音叠加 85dB 稳态噪声，`CER_有降噪 ≤ 0.7 × CER_无降噪` 即相对下降 ≥30% 通过，模型缺失时 skip），AC-2.9.1 完成判定以技术设计 §3.6.6 为准；本计划未含该评测实现。

**文件：**
- 修改：`docs/产品规格/speechflow-需求文档.md`（AC-2.3.1/AC-2.7.1/AC-2.9.1 状态从规划中→已实现，若功能完成）
- 修改：`docs/技术设计/speechflow-技术设计文档.md`（§7 进度表更新为已实现）

**接口：**
- 依赖输入：任务 1-13 全部完成
- 对外产出：文档状态与代码一致

**背景：** 实现完成后同步文档状态（需求文档 §6 实现进度对照 + 技术设计 §7）。

- [ ] **步骤 1：全量测试**

运行：`pytest tests/ -v`
预期：PASS（全部）

- [ ] **步骤 2：冒烟验证（手动）**

```bash
python -c "from asr.processor import AudioProcessor; print('import ok')"
python -c "from asr.router import AudioRouter; from vad import create_vad; print('import ok')"
```

预期：无 import 错误

- [ ] **步骤 3：更新文档状态**

- 需求文档 §6 进度表：REQ-2.7/2.8/2.9 状态改为 ✅ 已实现
- 技术设计 §7 待实现表：AudioProcessor/AudioRouter/VAD/增强级/model 参数改为 ✅ 已实现（注明实现文件）

- [ ] **步骤 4：提交**

```bash
git add docs/
git commit -m "docs: mark REQ-2.7/2.8/2.9 as implemented"
```

---

## 自检清单

**规格覆盖度核对（实现者执行）：**
- REQ-2.7（model 参数、auto/standard/enhanced、model_applied）→ 任务 6/11 ✅
- REQ-2.8（BPF+MEDFILT、scipy 降级）→ 任务 4/5 ✅
- REQ-2.9（VAD 判停、非流式整句识别、逐帧降噪消除）→ 任务 3/7/8/9 ✅
- §3.1 契约（错误码、preprocess 取值、model 参数、字段回显）→ 任务 11/13 ✅
- 15s 超时、0.8s 展示、回落时 reset_cooldown（冷却作用域=回落后防重复）→ 任务 8 ✅
- 删除 asr/offline.py + asr/engine.py → 任务 10/12 ✅
- uploads 清理迁移 → 任务 1 ✅

# 降噪/路由链路修正实施计划（GTCRN 场景化启用 + auto 路由修正）

> **面向 Agent 执行者：** 必需子技能：使用 superpower-subagent-driven-development（推荐）或 superpower-executing-plans 按任务逐项执行本计划。步骤使用复选框（`- [ ]`）语法进行跟踪。

**目标：** 将默认链路（standard/auto）从「无条件 GTCRN 降噪」改为「默认 l0 直识 + 低 SNR 场景化启用 GTCRN」，修复失效的 SNR 估计算法，增强级（BPF+MEDFILT）仅保留给 `model=enhanced` 手动场景。

**架构：** 新增配置 `sherpa.asr.denoise_enabled`（默认 false）；`estimate_snr_db` 噪声基底改为整段 RMS 低分位数；`AudioProcessor.transcribe` 增加 `denoise` 三态参数（enhanced 强制 / 显式参数 / 配置默认）；`AudioRouter` 的 auto 决策从「低 SNR → 增强级」改为「低 SNR → 只开 GTCRN」。

**技术栈：** numpy（分帧/分位数）、scipy（现有增强级）、sherpa-onnx（现有）、pytest。

**规格：** `docs/superpowers/specs/2026-08-26-denoise-routing-design.md`（本计划论证以规格为准，规格随计划一同流转，执行者需同时阅读两者）

## 全局约束

- 对外 API 契约不变：`POST /api/transcribe` 的 `model`（auto/standard/enhanced）与 `preprocess`（auto/none）参数、`preprocess_applied`/`model_applied` 回显、前端三档 UI 均不变。
- `preprocess_applied` 回填唯一权威：`AudioProcessor.transcribe()` 内部（`"none"`/`"l0"`/`"l0+enhanced"`），不含降噪信息。
- 降级哲学：任一依赖缺失（GTCRN/VAD/标点/scipy）→ 降级跳过该级并打 `warning`，不中断主流程；仅解码失败返回 400。
- `preprocess="none"` 与 `model="enhanced"` 互斥（422）不变。
- 实时路径 `main.py::_run_transcribe_task` 调用 `transcribe(pcm, sr=16000, enhanced=False, normalize=True)` 不传 `denoise`（走配置默认）。
- `snr_threshold` 语义变更：从「增强级启用阈值」变为「GTCRN 启用阈值（auto 模式）」，默认 15 → 10。
- 编码 UTF-8、`newline="\n"`；测试运行 `pytest tests/ -q`（项目根目录）；单测不加载真实模型（stub/monkeypatch）。
- 提交规范：每个任务独立 commit，commit message 前缀 `feat:`/`fix:`/`test:`/`docs:` 按内容。

---

### Task 1：文档修订（需求 AC + 技术设计 + 决策记录）

**文件：**
- 修改：`docs/产品规格/speechflow-需求文档.md`
- 修改：`docs/技术设计/speechflow-技术设计文档.md`
- 修改：`docs/参考/设计决策记录.md`

**接口：**
- 依赖输入：规格 `docs/superpowers/specs/2026-08-26-denoise-routing-design.md` §3.7 修订表
- 对外产出：与后续代码行为一致的需求/设计口径

- [ ] **步骤 1：修订需求文档 §2.3 标准链路定义**

`docs/产品规格/speechflow-需求文档.md` §2.3「标准链路（`model=standard`，目标架构）」小节，将：

```
- **标准链路（`model=standard`，目标架构）**：`解码 → AudioProcessor（标准化 + GTCRN 降噪 + Paraformer ASR + 标点恢复）`
```

替换为：

```
- **标准链路（`model=standard`，目标架构）**：`解码 → AudioProcessor（标准化 + Paraformer ASR + 标点恢复）`
  - GTCRN 降噪**默认关闭**（配置 `sherpa.asr.denoise_enabled`，默认 `false`；2026-08 消融实测：干净/半干净场景 GTCRN 使平均 CER 0.1783→0.2127 恶化）；`denoise_enabled=true` 时恢复 `标准化 + GTCRN + Paraformer`。
```

- [ ] **步骤 2：修订需求文档 §2.7 auto 语义与增强链路**

§2.7「自适应链路选择（`auto` 模式，由 AudioRouter 完成）」小节，将：

```
- SNR 低于阈值（如 < 15dB）或噪声特征匹配广播模式（FM / AM）时，自动选择增强链路；
```

替换为：

```
- SNR 低于阈值（默认 10dB）时，**自动启用 GTCRN 降噪**（不启用 BPF+MEDFILT 增强级——消融实测增强级在噪声场景平均 CER +0.07~+0.08 大幅有害）；增强级（BPF+MEDFILT）仅由 `model=enhanced` 手动启用，适用于已知的高噪声广播录音（FM / AM 解调音频）。
```

- [ ] **步骤 3：修订需求文档 §2.9 实时链路降噪**

§2.9「系统行为」第 2 条，在"人声结束后整段降噪"描述末尾追加：

```
- **降噪默认关闭（配置 `denoise_enabled`）**：实时与文件路径共用 AudioProcessor，`denoise_enabled=false`（默认）时整段不做 GTCRN 降噪、直接识别；嘈杂环境可在配置中开启。
```

- [ ] **步骤 4：修订需求文档 AC-2.7.1 / AC-2.7.2 / AC-2.9.1**

AC-2.7.1（`docs/产品规格/speechflow-需求文档.md` §7），将：

```
- `model=standard` 时使用标准链路（AudioProcessor：标准化+GTCRN+Paraformer），`preprocess_applied` 返回 `l0`，`model_applied` 返回 `standard`；
```

替换为：

```
- `model=standard` 时使用标准链路（AudioProcessor：标准化+Paraformer，GTCRN 按 `denoise_enabled` 配置），`preprocess_applied` 返回 `l0`，`model_applied` 返回 `standard`；
```

AC-2.7.1 中 `model=auto` 一条，将：

```
- `model=auto` 时系统自动分析噪声水平选择链路，响应中回显实际生效值；
```

替换为：

```
- `model=auto` 时系统自动分析噪声水平：SNR < 阈值（默认 10dB）时启用 GTCRN 降噪（不启用增强级），`model_applied` 回显 `standard`；响应中回显实际生效值；
```

AC-2.7.2 首条末尾追加适用范围：

```
- （适用范围）"明显更优"针对**高噪声广播录音**（FM / AM 解调音频）；播音室干净播报不保证 enhanced 优于 standard（2026-08 实测：广播类 6 样本中仅电台频率类 1 样本 enhanced<standard）。
```

AC-2.9.1 首条，在"降噪后 CER 增量 ≤5 个百分点"后追加：

```
- 降噪默认关闭（`denoise_enabled=false`）；显式开启（`model=enhanced` 或配置）时适用上述保真度口径。
```

- [ ] **步骤 5：修订技术设计 §3.6.2 与 §3.6.6**

`docs/技术设计/speechflow-技术设计文档.md` §3.6.2「持有的模型实例」表，降噪行末尾追加：

```
（2026-08 修订：`denoise_enabled` 配置默认 false，standard/auto 链路不降噪；enhanced 链路强制降噪。消融与噪声补测证据见 设计决策记录 新条目）
```

§3.6.6「评测方法」末尾追加：

```
- **2026-08 真实场景扩展校准**：NoiseX-92 真实噪声（babble/factory/white/pink/volvo）× SNR 5/10/15dB × 16 干净语音 = 240 组合实测：GTCRN 在 SNR 5-10dB 的 babble/factory/volvo/pink 上有小幅正收益（CER −0.01~−0.02），white 噪声与 SNR≥15dB 时有害（+0.007~+0.032）；BPF+MEDFILT 增强级在所有噪声场景大幅有害（+0.04~+0.13）。据此 GTCRN 改为场景化启用（`denoise_enabled` / auto 低 SNR），增强级仅 `model=enhanced`。
```

- [ ] **步骤 6：修订技术设计 §3.8.2 与 §3.8.3**

§3.8.2 路由表，将：

```
| file | auto | SNR 分析后选择 | 低噪声走标准，高噪声走增强 |
```

替换为：

```
| file | auto | SNR 分析后选择 | SNR < 阈值（默认 10dB）→ 启用 GTCRN（不启用增强级）；否则 l0 直识 |
```

§3.8.3「SNR 分析」算法描述，将编号 2 整条：

```
2. 取前 0.5s 作为噪声基底参考（假设开头为纯噪声段），计算其 RMS 作为噪声电平 `noise_rms`；若无语音段可参考，回退到整段低分位；
```

替换为：

```
2. 分帧（20ms/帧）计算各帧 RMS，取整段帧 RMS 的 10% 分位数作为噪声电平 `noise_rms`（替代原"前 0.5s"假设——真实音频开头即语音导致原算法失真，2026-08 实测正常样本被算出 −63dB）；`noise_rms ≥ total_rms` 时视为无噪声基底，按高 SNR（40dB）处理；
```

§3.8.3 判定一条，将 `snr_db < snr_threshold`（默认 15dB，配置见 §5 `audio_router.snr_threshold`）→ 增强链路 替换为：

```
- **判定**：`snr_db < snr_threshold`（默认 10dB，配置见 §5 `audio_router.snr_threshold`）→ 启用 GTCRN 降噪（`RoutingResult.denoise=True`，`enhanced=False`）；否则 l0 直识。增强级（BPF+MEDFILT）仅在 `model=enhanced` 时启用。
```

- [ ] **步骤 7：设计决策记录新增条目**

`docs/参考/设计决策记录.md` 末尾追加：

```
## 13. 为什么 GTCRN 降噪默认关闭、按场景启用

**当时的思考（2026-08-26，消融实测驱动）：**

需求 §2.9 假设"噪声压低识别率 → GTCRN 降噪提升识别"。四链路消融（l0 / l0+gtcrn / l0+enhanced / l0+gtcrn+enhanced）实测：

- samples/zh 23 个真实音频：l0 平均 CER 0.1783 最优；GTCRN 使其恶化到 0.2127（13/23 样本变差），仅带 BGM 场景有实质收益（1.mp3 歌曲 −0.136）；
- test_wavs 16 个干净语音 + NoiseX-92 真实噪声 240 组合：GTCRN 在 SNR 5-10dB 的 babble/factory/volvo/pink 上有小幅正收益（−0.01~−0.02），white 噪声与 SNR≥15dB 时有害；
- BPF+MEDFILT 增强级仅窄带广播（8.mp3 电台频率 −0.039）与 8k 低采样（−0.036）有益，其余场景（含全部噪声场景 +0.04~+0.13）大幅有害；
- 原 `estimate_snr_db` 的"前 0.5s 纯噪声"假设在真实音频上失效（正常样本算出 −63dB），auto 路由把 17/23 样本导向最差链路。

选择：GTCRN 默认关闭（`denoise_enabled=false`）；auto 模式修复 SNR 算法后仅在 SNR<10dB 时启用 GTCRN；增强级仅 `model=enhanced` 手动启用。

**代码证据：** `asr/preprocess.py::estimate_snr_db`、`asr/processor.py::AudioProcessor.transcribe`、`asr/router.py::AudioRouter.route`、`config.yaml sherpa.asr.denoise_enabled`
```

- [ ] **步骤 8：提交**

```bash
git add docs/产品规格/speechflow-需求文档.md docs/技术设计/speechflow-技术设计文档.md docs/参考/设计决策记录.md
git commit -m "docs: 修订降噪/路由链路口径（GTCRN 场景化启用 + auto 只开 GTCRN + SNR 算法修复说明）"
```

---

### Task 2：修复 `estimate_snr_db`（低分位数噪声基底）

**文件：**
- 修改：`asr/preprocess.py:37-52`（`estimate_snr_db`）
- 新建：`tests/test_snr.py`

**接口：**
- 依赖输入：无（独立函数）
- 对外产出：`estimate_snr_db(pcm: np.ndarray, sr: int) -> float`（签名不变，语义修正：干净语音 >20dB、SNR 5dB 含噪 <10dB、随噪声强度单调）

- [ ] **步骤 1：编写失败的测试**

新建 `tests/test_snr.py`：

```python
"""estimate_snr_db 修复后测试：低分位数噪声基底"""
import numpy as np
import pytest

from asr.preprocess import estimate_snr_db


def _sine(sr=16000, sec=2.0, freq=440.0, amp=0.1):
    """0.5s 正弦 + 1.5s 静音（模拟"语音+停顿"结构；纯正弦无静音帧会使
    分位数噪声估计把信号当噪声，故测试样本必须含静音段）"""
    n = int(sr * sec)
    t = np.arange(n) / sr
    sig = amp * np.sin(2 * np.pi * freq * t)
    sig[int(sr * 0.5):] = 0.0
    return sig.astype(np.float32)


def _add_noise(clean, noise_amp):
    rng = np.random.default_rng(7)
    noise = (rng.standard_normal(len(clean)) * noise_amp).astype(np.float32)
    return (clean + noise).astype(np.float32)


def test_clean_sine_high_snr():
    snr = estimate_snr_db(_sine(), 16000)
    assert snr > 20.0, f"干净正弦（含静音段）应高 SNR，实际 {snr:.1f}dB"


def test_noisy_sine_low_snr():
    clean = _sine()
    noisy = _add_noise(clean, noise_amp=0.05)  # 噪声 RMS 0.05，信号 RMS 0.05
    snr = estimate_snr_db(noisy, 16000)
    assert snr < 15.0, f"强噪正弦应低 SNR，实际 {snr:.1f}dB"


def test_snr_monotonic_with_noise_level():
    clean = _sine()
    snrs = [estimate_snr_db(_add_noise(clean, a), 16000) for a in (0.001, 0.01, 0.05)]
    assert snrs[0] > snrs[1] > snrs[2], f"SNR 应随噪声强度单调递减: {snrs}"


def test_int16_input_handled():
    """int16 输入（解码后原始 PCM）应正确处理"""
    clean = _sine()
    pcm16 = (clean * 32767).astype(np.int16)
    snr = estimate_snr_db(pcm16, 16000)
    assert snr > 20.0
```

- [ ] **步骤 2：运行测试并确认其失败**

运行：`pytest tests/test_snr.py -v`
预期：`test_clean_sine_high_snr` FAIL（当前实现假设前 0.5s 为噪声，正弦信号无静音段 → 噪声估计错误）

- [ ] **步骤 3：编写最小实现**

`asr/preprocess.py` 中替换 `estimate_snr_db` 函数体：

```python
def estimate_snr_db(pcm: np.ndarray, sr: int) -> float:
    """估算信噪比（dB）：整段帧 RMS 低分位数作噪声基底，能量相减

    2026-08 修复：原实现取"前 0.5s 作噪声基底"，真实音频开头即语音导致
    SNR 严重失真（正常样本被算成 -63dB）。改为分帧（20ms）后取整段
    帧 RMS 的 10% 分位数作为噪声电平估计，对"开头即语音/音乐"鲁棒。
    """
    if len(pcm) == 0:
        return float("inf")
    x = pcm.astype(np.float32)
    if x.dtype == np.float32 and (abs(x.max()) <= 1.0 if x.size else True):
        pass  # 已是 [-1,1]
    else:
        x = x / 32768.0
    frame_len = max(int(0.02 * sr), 1)          # 20ms 帧
    n_frames = max(len(x) // frame_len, 1)
    frames = x[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-9)
    noise_rms = float(np.percentile(frame_rms, 10))  # 低分位帧 = 噪声基底
    total_rms = float(np.sqrt(np.mean(x ** 2) + 1e-9))
    if noise_rms >= total_rms:
        # 无噪声基底（分位数估计≈整段能量，如纯信号）：按高 SNR 处理，防病态
        return 40.0
    signal_rms = float(np.sqrt(max(total_rms ** 2 - noise_rms ** 2, 1e-9)))
    return 20.0 * np.log10(signal_rms / noise_rms)
```

- [ ] **步骤 4：运行测试并确认其通过**

运行：`pytest tests/test_snr.py -v`
预期：4 个用例全部 PASS

- [ ] **步骤 5：提交**

```bash
git add asr/preprocess.py tests/test_snr.py
git commit -m "fix: estimate_snr_db 改用整段帧RMS低分位数作噪声基底（修复前0.5s假设失真）"
```

---

### Task 3：配置键 `sherpa.asr.denoise_enabled`

**文件：**
- 修改：`utils/config.py:34-42`（`DEFAULT_CONFIG` 的 `sherpa.asr`）
- 修改：`config.yaml:20-23`（`sherpa.asr`）
- 修改：`tests/test_status_api.py` 或新建 `tests/test_config_keys.py`（配置键断言）

**接口：**
- 依赖输入：任务 2 无；本任务独立
- 对外产出：`load_config()["sherpa"]["asr"]["denoise_enabled"]`（默认 `False`）

- [ ] **步骤 1：编写失败的测试**

新建 `tests/test_config_keys.py`：

```python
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
    text = text.replace("punctuation_model: models/punct-zh/model.onnx",
                        "punctuation_model: models/punct-zh/model.onnx\n    denoise_enabled: true")
    target.write_text(text, encoding="utf-8")
    cfg = load_config(str(target))
    assert cfg["sherpa"]["asr"]["denoise_enabled"] is True
```

- [ ] **步骤 2：运行测试并确认其失败**

运行：`pytest tests/test_config_keys.py -v`
预期：FAIL（`KeyError: 'denoise_enabled'`）

- [ ] **步骤 3：编写最小实现**

`utils/config.py` 的 `DEFAULT_CONFIG["sherpa"]["asr"]` 字典中，在 `"punctuation_model"` 行后追加：

```python
            "punctuation_model": "models/punct-zh/model.onnx",
            # 2026-08：GTCRN 降噪默认关闭（消融实测干净场景有害 +0.034）；
            # standard/auto 链路按此开关，enhanced 链路强制降噪不受影响。
            "denoise_enabled": False,
```

`config.yaml` 的 `sherpa.asr` 段，在 `punctuation_model` 行后追加：

```yaml
    punctuation_model: models/punct-zh/model.onnx     # 标点模型（OfflinePunctuation 使用，可选，缺失降级无标点）
    denoise_enabled: false                            # GTCRN 降噪默认关闭（消融实测：干净场景平均有害 +0.034，仅带 BGM 有益）
```

同时 `config.yaml` 的 `sherpa.audio_router` 段，将：

```yaml
    snr_threshold: 15                         # SNR 阈值（dB）：低于则视为噪声环境走增强级
```

替换为：

```yaml
    snr_threshold: 10                         # SNR 阈值（dB）：低于则 auto 模式启用 GTCRN 降噪（不再走增强级）
```

`utils/config.py` 的 `DEFAULT_CONFIG["sherpa"]["audio_router"]`，将 `"snr_threshold": 15,` 替换为 `"snr_threshold": 10,`（与 config.yaml 对齐）。

- [ ] **步骤 4：运行测试并确认其通过**

运行：`pytest tests/test_config_keys.py -v`
预期：3 个用例全部 PASS

- [ ] **步骤 5：提交**

```bash
git add utils/config.py config.yaml tests/test_config_keys.py
git commit -m "feat: 新增配置 sherpa.asr.denoise_enabled（GTCRN 降噪默认关闭）"
```

---

### Task 4：AudioProcessor `denoise_enabled` 开关 + `denoise` 三态参数

**文件：**
- 修改：`asr/processor.py:79-92`（`__init__`）、`asr/processor.py:178-215`（`transcribe`）
- 修改：`tests/test_processor.py`

**接口：**
- 依赖输入：任务 3 的配置键（main.py 接线在任务 6）
- 对外产出：
  - `AudioProcessor.__init__(self, model_dir, denoiser_model=None, punct_model_path=None, router=None, denoise_enabled=False)`
  - `transcribe(self, pcm, sr, enhanced=False, normalize=True, denoise: Optional[bool] = None) -> dict`——`denoise` 优先级：`enhanced=True` 强制 True；否则 `denoise` 显式值；否则 `self._denoise_enabled`

- [ ] **步骤 1：编写失败的测试**

`tests/test_processor.py` 追加以下用例：

```python
class FakeDenoiser:
    """记录调用的假降噪器（返回原样 samples）"""
    def __init__(self):
        self.calls = 0

    def run(self, pcm, sr):
        self.calls += 1
        return type("D", (), {"samples": list(pcm.astype(np.float32))})()


@pytest.fixture
def processor_with_denoiser(monkeypatch):
    """带假降噪器的 AudioProcessor（recognizer/punct stub）"""
    import asr.processor as p
    monkeypatch.setattr(p.AudioProcessor, "_create_recognizer", lambda self: StubRecognizer())
    monkeypatch.setattr(p.AudioProcessor, "_create_punct",
                        lambda self, punct_model_path=None: StubPunct())
    ap = p.AudioProcessor(model_dir="models/paraformer-zh",
                          denoiser_model="models/denoiser-gtcrn/model.onnx")
    ap._denoiser = FakeDenoiser()
    return ap


def test_denoise_disabled_by_default(processor_with_denoiser):
    ap = processor_with_denoiser
    ap.transcribe(np.zeros(16000, dtype=np.int16), 16000)
    assert ap._denoiser.calls == 0


def test_denoise_enabled_config(monkeypatch):
    import asr.processor as p
    monkeypatch.setattr(p.AudioProcessor, "_create_recognizer", lambda self: StubRecognizer())
    monkeypatch.setattr(p.AudioProcessor, "_create_punct",
                        lambda self, punct_model_path=None: StubPunct())
    ap = p.AudioProcessor(model_dir="models/paraformer-zh",
                          denoiser_model="models/denoiser-gtcrn/model.onnx",
                          denoise_enabled=True)
    ap._denoiser = FakeDenoiser()
    ap.transcribe(np.zeros(16000, dtype=np.int16), 16000)
    assert ap._denoiser.calls == 1


def test_denoise_param_overrides_config(processor_with_denoiser):
    ap = processor_with_denoiser  # denoise_enabled=False
    ap.transcribe(np.zeros(16000, dtype=np.int16), 16000, denoise=True)
    assert ap._denoiser.calls == 1


def test_enhanced_forces_denoise(processor_with_denoiser):
    ap = processor_with_denoiser  # denoise_enabled=False
    ap.transcribe(np.zeros(16000, dtype=np.int16), 16000, enhanced=True)
    assert ap._denoiser.calls == 1


def test_denoise_not_applied_when_normalize_false(processor_with_denoiser):
    """normalize=False 时降噪跳过（输入契约不满足），即使 denoise 强制"""
    ap = processor_with_denoiser
    ap.transcribe(np.zeros(16000, dtype=np.int16), 16000, denoise=True, normalize=False)
    assert ap._denoiser.calls == 0
```

- [ ] **步骤 2：运行测试并确认其失败**

运行：`pytest tests/test_processor.py -v`
预期：新增用例 FAIL（`_denoise_enabled` 不存在 / transcribe 无条件降噪）

- [ ] **步骤 3：编写最小实现**

`asr/processor.py` `__init__` 签名与存储：

```python
    def __init__(self, model_dir: str, denoiser_model: Optional[str] = None,
                 punct_model_path: Optional[str] = None,
                 router: Optional = None,
                 denoise_enabled: bool = False):
        self._model_dir = model_dir
        self._router = router  # 本任务仅存储；任务 11 transcribe_bytes 用它决策 enhanced
        self._denoise_enabled = denoise_enabled  # 2026-08：GTCRN 降噪默认关闭
```

`asr/processor.py` `transcribe` 签名与降噪条件：

```python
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
```

（其余步骤 ③④⑤ 不变）

- [ ] **步骤 4：运行测试并确认其通过**

运行：`pytest tests/test_processor.py -v`
预期：原有用例 + 新增 5 个用例全部 PASS

- [ ] **步骤 5：提交**

```bash
git add asr/processor.py tests/test_processor.py
git commit -m "feat: AudioProcessor 降噪三态（enhanced强制/显式参数/配置默认），默认 l0 直识"
```

---

### Task 5：AudioRouter auto 决策更新（低 SNR → 只开 GTCRN）

**文件：**
- 修改：`asr/router.py:19-25`（`RoutingResult`）、`asr/router.py:39-70`（`route`）
- 修改：`asr/processor.py:236-253`（`transcribe_bytes` 消费 `denoise`）
- 修改：`tests/test_router.py`

**接口：**
- 依赖输入：任务 4 的 `transcribe(..., denoise=...)`
- 对外产出：
  - `RoutingResult(chain, enhanced, model_applied, denoise: Optional[bool] = None)`
  - `route()` 返回值语义：mic/standard → `denoise=None`；auto 低 SNR → `denoise=True, enhanced=False`；enhanced → `denoise=None`（AP 强制）

- [ ] **步骤 1：更新路由测试并确认失败**

`tests/test_router.py` 替换 `test_file_auto_low_snr_chooses_enhanced` 与 `test_file_auto_high_snr_chooses_standard`：

```python
def test_file_auto_low_snr_enables_denoise_not_enhanced(monkeypatch):
    """auto 低 SNR → 启用 GTCRN（denoise=True），不启用增强级（enhanced=False）"""
    router = AudioRouter(snr_threshold=10.0)
    monkeypatch.setattr("asr.router.estimate_snr_db", lambda pcm, sr: 5.0)
    r = router.route(source="file", model="auto", pcm=np.zeros(1600, dtype=np.int16))
    assert r.denoise is True
    assert r.enhanced is False
    assert r.model_applied == "standard"


def test_file_auto_high_snr_no_denoise(monkeypatch):
    """auto 高 SNR → 不降噪（denoise=None，走 AP 默认）"""
    router = AudioRouter(snr_threshold=10.0)
    monkeypatch.setattr("asr.router.estimate_snr_db", lambda pcm, sr: 25.0)
    r = router.route(source="file", model="auto", pcm=np.zeros(1600, dtype=np.int16))
    assert r.denoise is None
    assert r.enhanced is False


def test_file_standard_denoise_none():
    router = AudioRouter()
    r = router.route(source="file", model="standard")
    assert r.denoise is None
    assert r.enhanced is False


def test_file_enhanced_denoise_none_enhanced_true():
    """enhanced 链路的降噪由 AudioProcessor 强制，router 只标记 enhanced"""
    router = AudioRouter()
    r = router.route(source="file", model="enhanced")
    assert r.denoise is None
    assert r.enhanced is True
    assert r.model_applied == "enhanced"
```

运行：`pytest tests/test_router.py -v`
预期：FAIL（`RoutingResult` 无 `denoise` 字段 / 断言不匹配）

- [ ] **步骤 2：更新 `transcribe_bytes` 消费逻辑**

`asr/processor.py` `transcribe_bytes` 内，将 router 决策消费从：

```python
            if self._router is not None:
                r = self._router.route(source="file", model=model, pcm=pcm)
                enhanced, model_applied = r.enhanced, r.model_applied
```

替换为：

```python
            if self._router is not None:
                r = self._router.route(source="file", model=model, pcm=pcm)
                enhanced, model_applied, denoise = r.enhanced, r.model_applied, r.denoise
            else:
                # 无 ROUTER 时回退直判（与任务 2 相同）
                enhanced = (model == "enhanced")
                model_applied = "enhanced" if enhanced else "standard"
                denoise = None
```

并将后续 `result = self.transcribe(pcm, sr, enhanced=enhanced, normalize=(preprocess != "none"))` 替换为：

```python
            result = self.transcribe(pcm, sr, enhanced=enhanced,
                                     normalize=(preprocess != "none"),
                                     denoise=denoise)
```

（`preprocess=none` 与 `model=enhanced` 互斥兜底逻辑保持不变）

- [ ] **步骤 3：编写最小实现**

`asr/router.py`：

```python
@dataclass
class RoutingResult:
    """路由决策结果"""
    chain: str          # "realtime" | "standard" | "enhanced"
    enhanced: bool      # 是否启用增强级（BPF+MEDFILT）
    model_applied: str  # "standard" | "enhanced"（回显用）
    denoise: Optional[bool] = None  # 2026-08：None=按 AP 配置默认；True=强制 GTCRN（auto 低 SNR）
```

`route()` 中 auto 分支（替换 `if snr_db < self._snr_threshold:` 起的返回逻辑）：

```python
        if snr_db < self._snr_threshold:
            # 2026-08：低 SNR → 只启用 GTCRN 降噪（实测增强级在噪声场景大幅有害），
            # 不再走增强链路（BPF+MEDFILT 仅 model=enhanced 手动启用）
            return RoutingResult(chain="standard", enhanced=False,
                                 model_applied="standard", denoise=True)
        return RoutingResult(chain="standard", enhanced=False,
                             model_applied="standard", denoise=None)
```

（mic / standard / enhanced 分支返回 `denoise=None`，仅在 `enhanced` 分支保持 `enhanced=True`）

- [ ] **步骤 4：运行测试并确认其通过**

运行：`pytest tests/test_router.py tests/test_processor.py -v`
预期：全部 PASS

- [ ] **步骤 5：提交**

```bash
git add asr/router.py asr/processor.py tests/test_router.py
git commit -m "feat: auto 路由低SNR只启用GTCRN（RoutingResult.denoise），增强级仅enhanced手动"
```

---

### Task 6：main.py 接线 `denoise_enabled`

**文件：**
- 修改：`main.py:174-189`（`_init_asr`）

**接口：**
- 依赖输入：任务 3 配置键、任务 4 `AudioProcessor.__init__(denoise_enabled=...)`
- 对外产出：运行实例的 AudioProcessor 按配置启用降噪开关

- [ ] **步骤 1：修改构造调用**

`main.py` `_init_asr` 中 `cfg_asr` 读取后追加一行，并将 `AudioProcessor(...)` 调用补参：

```python
            cfg_asr = self.config.get("sherpa", {}).get("asr", {})
            model_dir = cfg_asr.get("model_dir", "models/paraformer-zh")
            denoiser_model = cfg_asr.get("denoiser_model")
            punct_model_path = cfg_asr.get("punctuation_model")
            denoise_enabled = cfg_asr.get("denoise_enabled", False)   # 2026-08：GTCRN 降噪默认关闭
            ar = self.config.get("sherpa", {}).get("audio_router", {})
            router = AudioRouter(
                default_model=ar.get("default_model", "auto"),      # 裁决 B（加注落实）
                snr_threshold=ar.get("snr_threshold", 10.0),
                snr_analysis_enabled=ar.get("snr_analysis_enabled", True),
            )
            self._audio_processor = AudioProcessor(
                model_dir=model_dir,
                denoiser_model=denoiser_model,
                punct_model_path=punct_model_path,
                router=router,          # 传给 AP 供 transcribe_bytes 决策（任务 11 使用）
                denoise_enabled=denoise_enabled,
            )
```

> 注：`snr_threshold` 默认值同步 15.0 → 10.0（与配置键一致；`config.yaml` 已在任务 1/3 覆盖）。

- [ ] **步骤 2：运行既有主流程测试确认无回归**

运行：`pytest tests/test_listen_state.py tests/test_realtime_asr.py -q`
预期：全部 PASS（实时路径 `transcribe(pcm, sr=16000, enhanced=False, normalize=True)` 不传 denoise → 走配置默认 False）

- [ ] **步骤 3：提交**

```bash
git add main.py
git commit -m "feat: main.py 接线 denoise_enabled 配置（AudioProcessor 构造）"
```

---

### Task 7：全量验证与报告更新

**文件：**
- 修改：`docs/测试验证/语音识别准确率评测报告.md`（追加变更后结果）
- 运行产物：`tools/eval_zh_results/report.json`（覆盖）

**接口：**
- 依赖输入：任务 2-6 全部完成

- [ ] **步骤 1：跑本地评测确认默认链路 CER 提升**

运行：

```bash
cd /root/speechflow && python tools/eval_zh_asr.py --stage asr 2>&1 | tail -8
```

预期：默认链路（standard，l0 直识）平均 CER ≈ 0.1783（此前 0.2127），平均准确率 ≈ 82%

- [ ] **步骤 2：跑噪声补测确认 auto 路由决策**

运行：

```bash
cd /root/speechflow && python tools/noise_ablate.py 2>&1 | tail -20
```

预期：全部组合平均 l0 CER ≈ 0.1393；auto 路由（SNR<10 → denoise）与 oracle 最优匹配率 ≥80%（低 SNR 档）

- [ ] **步骤 2b：复核 SNR 路由映射**

运行：

```bash
cd /root/speechflow && python tools/verify_router_hypothesis.py 2>&1 | tail -12
```

预期：修复后 `estimate_snr_db` 对干净样本输出 >20dB（原实现曾算成 −63dB）；SNR<10 样本的 auto 决策（denoise）与 oracle 最优链路匹配率 ≥80%

- [ ] **步骤 3：跑完整测试套件**

运行：`cd /root/speechflow && pytest tests/ -q`
预期：全部 PASS（含新增 test_snr.py / test_config_keys.py、更新的 test_router.py / test_processor.py）

- [ ] **步骤 4：`model=enhanced` 手动复测广播场景**

运行：

```bash
cd /root/speechflow && python - <<'EOF'
import sys; sys.path.insert(0, ".")
from pathlib import Path
from asr.processor import AudioProcessor
p = AudioProcessor(model_dir="models/paraformer-zh",
                   denoiser_model="models/denoiser-gtcrn/model.onnx",
                   punct_model_path="models/punct-zh/model.onnx")
r = p.transcribe_bytes((Path("samples/zh/8.mp3")).read_bytes(), source="eval", model="enhanced")
print("enhanced:", r["text"][:80])
r2 = p.transcribe_bytes((Path("samples/zh/8.mp3")).read_bytes(), source="eval", model="standard")
print("standard:", r2["text"][:80])
EOF
```

预期：`model_applied` 分别为 `enhanced`/`standard`；enhanced 链路正常执行（含 GTCRN+BPF+MEDFILT），不报错

- [ ] **步骤 5：更新评测报告**

`docs/测试验证/语音识别准确率评测报告.md` 汇总表下方追加：

```markdown
> **2026-08-26 链路修正后复测**：默认链路（standard，GTCRN 默认关闭）平均 CER 由 0.2127 降至 ≈0.1783；
> auto 模式 SNR<10dB 时启用 GTCRN（实测低 SNR 真实噪声有益），增强级仅 `model=enhanced` 手动启用。
> 复测数据见 `tools/eval_zh_results/report.json`。
```

- [ ] **步骤 6：提交**

```bash
git add docs/测试验证/语音识别准确率评测报告.md tools/eval_zh_results/report.json
git commit -m "docs: 链路修正后复测结果（默认链路 CER 0.2127→0.1783）"
```

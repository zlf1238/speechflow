---
tags:
  - 技术设计
  - API
aliases:
  - API清单
  - sherpa-onnx API
created: 2026-08-11
---

# sherpa_onnx API 使用清单

> 2026-08-11
> 状态：已实现（依据当前代码梳理，sherpa-onnx 1.13.4）
> 范围：本项目生产代码中对 sherpa_onnx 的全部 API 使用点、参数、时序与已知注意点

---

## 0. 总览

- 生产代码共 **2 个模块**：`asr/engine.py`（转写引擎）、`wakeword/detector.py`（唤醒词检测）
- 使用到的 sherpa-onnx **能力面 3 个**：流式 ASR（OnlineRecognizer）、关键词检测（KeywordSpotter）、标点恢复（OfflinePunctuation）
- 全部 **CPU 推理**（`provider="cpu"`，`num_threads=1`）
- 其余能力面（TTS、说话人识别、VAD 等）**未使用**

| 模块 | 职责 | 用到的能力面 |
|:---|:---|:---|
| `asr/engine.py` | 实时 + 文件转写 | OnlineRecognizer（流式）、OfflinePunctuation |
| `wakeword/detector.py` | 唤醒词检测 | KeywordSpotter |

---

## 1. asr/engine.py —— 转写引擎

### 1.1 创建识别器（`__init__`，约 228 行）

```python
self._recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
    tokens=self._tokens,
    encoder=self._encoder,        # encoder.fp32/int8.onnx
    decoder=self._decoder,
    joiner=self._joiner,
    num_threads=1,
    sample_rate=16000,
    feature_dim=80,
    enable_endpoint_detection=True,
    rule1_min_trailing_silence=...,   # endpoint_config 注入
    rule2_min_trailing_silence=...,
    rule3_min_utterance_length=...,
    provider="cpu",
    decoding_method="modified_beam_search",  # 有热词时；否则 greedy_search
    hotwords_file=...,                        # models/hotwords.txt，可空
    hotwords_score=2.0,
)
```

关键说明：

- 模型文件：`models/asr-zipformer-zh-int8`（encoder/decoder/joiner + tokens.txt），fp32 优先、int8 兜底；
- **热词依赖 decoding_method**：`hotwords_file` 非空时必须 `modified_beam_search`（greedy_search 会报错），代码按有无热词自动切换；
- 端点检测：三规则（尾静音/最短话语）由 `endpoint_config`（config.yaml）注入，默认 2.4s / 1.2s / 300。

### 1.2 标点恢复（`__init__`，约 259 行）

```python
self._punct = sherpa_onnx.OfflinePunctuation(
    sherpa_onnx.OfflinePunctuationConfig(
        model=sherpa_onnx.OfflinePunctuationModelConfig(
            ct_transformer="models/punct-zh/model.onnx",
            num_threads=1,
        )
    )
)
```

- 模型缺失/加载失败 → `self._punct = None`，`add_punctuation()` 原样返回文本，**不阻断 ASR 主链路**。

### 1.3 流式转写时序（`create_stream` / `feed_stream` / `finalize_stream`）

```
stream = recognizer.create_stream()          # 每次识别新建流
stream.accept_waveform(16000, samples)       # 喂 PCM（float32 归一化 [-1,1]）
while recognizer.is_ready(stream):           # 可解码则循环解码
    recognizer.decode_stream(stream)
text = recognizer.get_result(stream)         # 1.13+ 返回 str
```

- `feed_stream`：实时逐字（部分结果）；`finalize_stream`：句尾取最终结果；
- 归一化规则：int16 → `/32768.0`；float32 峰值 >1 时按峰值归一。

### 1.4 文件转写（`_do_transcribe`，约 340 行）

```
stream = recognizer.create_stream()
0.5s/块 = 8000 samples：stream.accept_waveform → decode_stream 循环
末尾再循环 decode_stream 取尾部残余
text = recognizer.get_result(stream)          # 取最终文本
text = self.add_punctuation(text)             # 标点恢复（可选降级）
```

- 全程持有全局串行锁 `_transcribe_lock`，同刻仅一个转写任务。

---

## 2. wakeword/detector.py —— 唤醒词检测

> 方案选型背景见 [唤醒词专题](../对外讲解/04-唤醒词专题.md)。

### 2.1 创建检测器（`_create_spotter`，约 135 行）

```python
spotter = sherpa_onnx.KeywordSpotter(
    tokens=self._tokens,
    encoder=self._encoder,        # kws-zipformer-zh-en，encoder-epoch-13-avg-2 系列
    decoder=self._decoder,
    joiner=self._joiner,
    num_threads=self.num_threads,   # 默认 1
    max_active_paths=4,
    keywords_file=self._keywords_file,   # models/keywords.txt
    keywords_score=self.keywords_score,   # 1.0
    keywords_threshold=self.threshold,    # 0.25
    num_trailing_blanks=1,
    provider="cpu",
)
stream = spotter.create_stream()
```

- **关键词列表在构造时从 keywords.txt 读取** → 增删唤醒词必须整体重建 spotter（不是只重建 stream）；（为什么是这种设计、和其他方案的区别，见 [唤醒词专题](../对外讲解/04-唤醒词专题.md)）
- 重建采用"先构建新实例（含 ONNX 加载）→ 锁内原子替换引用"，避免主循环读到半成品。

### 2.2 逐帧检测时序（`process`，约 199 行）

```
stream.accept_waveform(16000, samples)      # 每 80ms 一帧，int16 → /32768.0
while spotter.is_ready(stream):
    spotter.decode_stream(stream)
    result = spotter.get_result(stream)     # 必须在循环内反复取！命中即返回
    if result: → 解析 keyword → spotter.reset_stream(stream) → 返回 keyword（未命中返回 None）
```

关键注意点：

- **KWS 结果是流式瞬时的**：命中后必须立即 `reset_stream` 清零；若整个解码循环结束后才取一次结果，命中早已清空 → 永远 0 命中；
- **KWS 无置信度输出**：`KeywordResult` 只含 keyword/tokens/timestamps/start_time，**没有 score/prob 字段**——`process()` 直接返回唤醒词文本，上层按"阈值触发"如实展示；
- **返回类型兼容**（1.13.4）：直接是显示名字符串（如"周望军"）；旧版可能是 JSON 字符串或对象，代码做了三方兼容。

### 2.3 热加载（`reload_keywords`，约 235 行）

- 前端增删唤醒词后调用 → `_create_spotter()` 整体重建 → 新关键词立即生效。

---

## 3. 双模型链路（容易混淆）

| 链路 | 模型目录 | 模型文件 | 用途 |
|:---|:---|:---|:---|
| **KWS 唤醒** | `models/kws-zipformer-zh-en` | `encoder-epoch-13-avg-2-chunk-16-left-64*.onnx` | 唤醒词检测 |
| **ASR 转写** | `models/asr-zipformer-zh-int8` | `encoder.int8.onnx` 等 | 唤醒后/文件转写 |
| **标点** | `models/punct-zh` | `model.onnx`（[CT-Transformer](../对外讲解/02-语音识别基础.md)） | 转写文本标点恢复 |

- 三套模型相互独立，参数互不影响；
- 热词（`models/hotwords.txt`）作用于 **ASR** 链路（同音纠错，如 小新/小心）；唤醒词作用于 **KWS** 链路。

---

## 4. 非生产使用点（测试/验证脚本）

| 文件 | 用途 | 使用的 API |
|:---|:---|:---|
| `test_kws.py` | KWS 冒烟 | `KeywordSpotter` |
| `verify_kws.py` / `verify_kws_report.py` | KWS 验证报告 | `KeywordSpotter` + `sherpa_onnx.lib._sherpa_onnx` 内部类型 |
| `tests/test_kws.py` / `tests/test_realtime_asr.py` | 测试导入检查 | 仅 `import sherpa_onnx` |

---

## 5. 未来扩展点（Qwen3-ASR）

- sherpa-onnx 1.13.4 已含 `OfflineModelConfig.qwen3_asr` 子配置（encoder/decoder/conv_frontend/tokenizer/**hotwords**/max_new_tokens/max_total_len 等）；
- 落地时在 `asr/engine.py` 新增第 4 个能力面：`OfflineRecognizer`（非流式），文件转写路由到 Qwen3，实时链路保持 OnlineRecognizer；
- 详见 [ASR引擎-Qwen3-ASR实施方案](../设计方案/ASR引擎-Qwen3-ASR实施方案.md)（待实现）。

---

## 关联文档

- [技术选型总纲](../对外讲解/01-技术选型总纲.md) — 整体技术选型与调研
- [ASR引擎-Qwen3-ASR实施方案](../设计方案/ASR引擎-Qwen3-ASR实施方案.md) — 下一代引擎方案

---

## 6. 版本与升级注意事项

- 当前 `sherpa-onnx 1.13.4`，Python 包为 `sherpa_onnx`（纯 Python 壳）+ `sherpa-onnx-core`（C++ 扩展）；
- 跨版本差异已在代码中兼容的点：`get_result` 返回 str 与对象、KWS 命中返回类型三种形态；
- 升级前需回归：热词 + modified_beam_search 组合、KWS 循环内取结果、标点降级路径。

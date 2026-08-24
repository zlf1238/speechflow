---
tags:
  - 技术设计
aliases:
  - 技术设计文档
created: 2026-07-12
---

# speechflow 技术设计文档（架构与实现）

> 维护状态：现行权威版本（整合自 2026-07-09 整体替换方案、KWS 替换方案、2026-07-10 录音转文字配置精简方案三份旧文档）
> 最后更新：2026-07-12（对齐需求文档：修正错误码、新增预处理层/文件保存策略设计）

---

## 0. 本文档边界（重要）

本仓库只保留**两份**顶层文档，职责严格分开：

| 文档 | 视角 | 回答的问题 | 包含 | 不包含 |
|:-----|:-----|:-----------|:-----|:-------|
| **需求文档**（`../产品规格/speechflow-需求文档.md`） | 产品 / 用户 | 系统**应该做什么**、对外**契约是什么** | 功能需求、用户操作流程、HTTP/IPC 接口字段、资源约束、范围 | 代码、类名、算法、状态机、文件清单、实施步骤 |
| 技术设计文档（`技术设计/speechflow-技术设计文档.md`） | 工程 | 系统**内部怎么做**、模块如何协作 | 组件图、状态机、类/函数签名、关键决策、配置/模型/部署、实施步骤 | 用户故事、操作流程图、对外契约的业务语义 |

**边界判定准则：**

- 对外契约（HTTP 字段、IPC 事件字段、错误码）的**唯一权威定义**在需求文档；本文档仅说明「哪个模块、用什么方式实现该契约」，不重新定义业务语义。
- 本文档包含的「模块接口签名」「状态机」「关键算法决策」「文件变更清单」「实施步骤」属于工程内部细节，需求文档不描述。
- 凡是需要决定「显示什么、字段叫什么」→ 回到需求文档；凡是需要决定「怎么算、类怎么写、模块怎么分」→ 在本文档。

> 标注【已实现】的模块为当前代码已落地；标注【规划中】的为已设计但尚未实现。进度对照见第 7 节。

---

## 1. 背景与技术栈演进

### 1.1 为什么从 OpenWakeWord 切换到 sherpa-onnx

早期方案（OpenWakeWord + Silero VAD + sklearn）存在根因问题：

- **中文误触发率高**：OpenWakeWord 的预训练骨干（Google speech_embedding，冻结复用）训练数据全为英文，中文声调/音节结构在英文音素空间区分度不足，此前 SVM→分类阈值调参均是在「用英文耳朵听中文」的前提下修修补补，天花板已到。（OpenWakeWord 技术细节、嵌入向量、SVM 后处理等详见 [唤醒词专题](../对外讲解/04-唤醒词专题.md)）
- **无本地 ASR 能力**：原只做唤醒检测，识别需转发给下游 HTTP ASR 服务；本项目应端到端自包含。
- **依赖过多**：`openwakeword` + `silero-vad` + `scikit-learn` + `joblib` + `onnxruntime`。

> 关于唤醒词方案的三代演进（音素匹配→端到端分类→开放词汇 Transducer；"嵌入匹配"为过渡形态，未独立成代）及本项目选型逻辑，见 [唤醒词专题](../对外讲解/04-唤醒词专题.md)。

### 1.2 现行方案（sherpa-onnx 统一技术栈）

- **KWS**：中英双语 Zipformer Transducer（`kws-zipformer-zh-en-3M-2025-12-20`，`KeywordSpotter`），开放词汇，自定义唤醒词只需 `keywords.txt`，无需重训模型。（方案演进对比见 [唤醒词专题](../对外讲解/04-唤醒词专题.md)）
- **ASR**：基于 sherpa-onnx `OnlineRecognizer`（流式识别器），文件转写与实时转写共用同一份模型。
- **收益**：中文误触发率大幅下降、具备本地 ASR、依赖收敛到 `sherpa-onnx` + `pypinyin` + `miniaudio`。

### 1.3 已删除的模块（历史留档）

| 模块 | 原因 |
|:-----|:-----|
| `wakeword/train.py` | KWS 改为文本配置，无需录音训练 |
| `wakeword/calibrator.py` | sherpa-onnx 方案不再需要校准 |
| `audio/vad.py` | 改用 sherpa-onnx 内置 Endpoint 检测 |
| `forwarder/` | 不再转发给下游 ASR 服务 |

---

## 2. 架构总览

### 2.1 组件关系图

```
┌─── speechflow 主进程（Windows 纯 CPU）──────────────────────────────┐
│                                                                     │
│   麦克风（每 80ms 一帧，16kHz 单声道 16bit）                         │
│        │                                                             │
│        └──→ WakeWordDetector(KeywordSpotter)  ←── IDLE 持续检测     │
│             │ 命中                                                   │
│             ├→ 取前 3 秒缓冲（deque）                                │
│             ├→ IPC 广播 wakeword_detected                            │
│             └→ 记录唤醒历史（供 Web 展示）                           │
│                                                                     │
│   ┌──── 语音识别引擎 ASREngine【已实现】────────────────────────┐  │
│   │  唯一一份模型（~160MB） + miniaudio 解码 + 串行锁            │  │
│   │     ├── OfflineASR（文件转写）【已实现】                     │  │
│   │     └── StreamASR（实时转写，_asr_stream + feed_stream）【已实现】 │
│   └─────────────────────────────────────────────────────────────┘  │
│                                                                     │
│   Web 管理后台（127.0.0.1:19531，FastAPI + uvicorn 后台线程）        │
│     ├── / 状态 + 唤醒词列表 + 唤醒历史 + 监听状态指示               │
│     ├── /api/wakewords（GET/DELETE/TOGGLE）                              │
│     ├── /ws/train 添加唤醒词                                        │
│     ├── /api/transcribe【已实现】                                   │
│     └── /ws/asr【已实现，桥接 IPC realtime_text/final_text】        │
│                                                                     │
│   IPC 服务器（127.0.0.1:19530，TCP 行式 JSON 广播）                  │
└─────────────────────────────────────────────────────────────────────┘
```

### 2.2 状态机（两状态：idle / listening）

**现行主循环（已实现）**：检测唤醒词 → 取缓冲 → 记录并广播 → 重置检测器与缓冲 → 回 IDLE。全程 `_is_processing` 标志保护，处理期间不重复响应命中，但持续喂帧给检测器以避免漏检。

**并行状态机（已实现，采用方案 A）**：

```
 IDLE(idle) ──KWS命中──→ RECORDING(listening) ──静音≥2s──→ IDLE(idle)
(只跑KWS)          (KWS+ASR)     说话结束      (final_text广播+回落)
```

> 实现说明：主循环以 `_listen_state`（`idle`/`listening`）驱动，进入 listening 时 `_set_listen_state("listening")` 广播 `state_changed` 并建设 `_asr_stream`；`_main_loop` 持续把帧喂给 ASR `feed_stream`，产生 `realtime_text` 增量；静音 ≥ 2s 且展示 ≥ 0.8s 后 `_finalize_listening()` 广播 `final_text` 并回落 `idle`。沿用 `_is_processing` 标志兼容现有主循环，冷却期（3s）在 listening 期间暂停计时（方案 A）。

**与监听状态指示（需求 §2.6）的衔接——采用方案 A**：
- 进入 RECORDING（即「聆听中 listening」）期间**暂停 KWS 冷却期计时**，回落完全由「连续静音 ≥ 2 秒（且最短展示 ≥ 0.8 秒）」决定（见下文冷却期说明）。避免在「用户唤醒后思考超过 2 秒」的窗口里冷却期仍计时、导致指令丢失。
- `state_changed` 事件由主循环在 IDLE ↔ RECORDING 切换时驱动：进入 RECORDING 广播 `{"event":"state_changed","state":"listening","wake_word":<命中词>}`；回落 IDLE 广播 `{"event":"state_changed","state":"idle","wake_word":null}`。事件字段定义见需求 §3.2。
- 静音回落采用轻量能量检测（不引入额外 VAD 模型，符合需求 §2.6 产品约束）；最短展示 0.8s、静音阈值 2s 为固定常量（见 §5）。

**主循环保护兼容**：现行主循环以 `_is_processing` 标志避免重复响应命中，两状态机以 `_listen_state`（RECORDING=listening）取代该标志；冷却期（3s）仍作用于 IDLE→RECORDING 后的误重触发防护，但与方案 A 一致——RECORDING 期间冷却期不计时。

### 2.3 音频流细节

- 帧大小：80ms（1280 samples @ 16kHz），由 `audio/capture.py` 回调产出。
- 环形缓冲：当前 `main.py` 使用固定长度 `deque`（maxlen = 3s/帧长）保存唤醒前音频；历史设计中的 `audio/ring_buffer.py` 已不再被主流程引用（保留文件供其他用途）。
- 唤醒后音频流（规划）：同一帧同时送入 KWS stream 与 ASR stream（两个独立 sherpa-onnx stream 实例）。

---

## 3. 核心模块设计

### 3.1 audio/capture.py【已实现】

- 类 `AudioCapture`，回调模式（非阻塞），每 80ms 回调一次，输出 int16 numpy 数组。
- 设备断开时自动重连（指数退避，最大间隔 30s）。
- 边界：设备不可用抛出 `AudioCaptureError`，上层捕获后重试 / 退出。

### 3.2 唤醒前缓冲（main.py deque）【已实现】

- `WakeFlowListener._audio_buffer`：固定长度 `deque`，单位「帧」。
- 容量计算：`buffer_seconds * 16000 / samples_per_frame`，避免误算成「样本数」导致缓冲时长失效。
- `get_buffer_audio(seconds)`：合并 deque 帧，取最后 N 秒样本。

### 3.3 wakeword/detector.py【已实现】

- 类 `WakeWordDetector`，内部为 `sherpa_onnx.KeywordSpotter`（基于 Zipformer 编码器的中文 Transducer 模型）。
- **关键决策**：模型文件优先用 **fp32**（Windows 下 int8 量化版可能有兼容性问题），回退 int8。
- **拼音转换**：使用 `pypinyin`（含多音字纠正表 `_PINYIN_TONE_OVERRIDES`，如「肖」→xiāo），**而非** `sherpa-onnx-cli text2token`——这是对早期方案的修正。
- 公开接口：
  - `__init__(model_dir, keywords_file, threshold=None, cooldown_seconds=None, num_threads=None)`：`threshold`/`cooldown_seconds`/`num_threads` 默认 `None`，内部回退到类常量（`DEFAULT_THRESHOLD=0.25`、`DEFAULT_COOLDOWN_SECONDS=3.0`、`DEFAULT_NUM_THREADS=1`）；`keywords_score` 为类常量 `DEFAULT_KEYWORDS_SCORE=1.0`，不通过构造函数传入。
  - `process(frame) → Optional[tuple[str, float]]`：返回 `(唤醒词, 置信度)`；sherpa-onnx KWS 不输出置信度，第二项固定 `None`。
  - `reload_keywords()`：热加载 `keywords.txt`（重建设整个 Spotter，因关键词在构造时读取）。
  - `add_keyword_chinese(text)` / `remove_keyword_chinese(text)`：运行时增删，写入 `keywords.txt` 后自动 `reload_keywords()`。
  - `reset()` / `reset_cooldown()`：唤醒处理完成后清理状态。
  - 废弃：`add_model` / `remove_model` / `update_classifier`（调用即抛 `NotImplementedError`）。
- 并发安全：`_lock` 保护 `_spotter`/`_stream` 引用，避免与 `reload_keywords` 竞争。

### 3.4 utils/ipc.py【已实现】

- 类 `IPCServer`：绑定 `127.0.0.1:port`（默认 19530），后台线程 accept，支持多客户端。
- `broadcast(event_dict)`：序列化为 JSON 行发给所有客户端；客户端断开自动清理。
- 新增 `subscribe(callback)`：进程内回调订阅（供 `WS /ws/asr` 桥接，无需 TCP 连接）。
- 事件：`wakeword_detected`（已实现）、`state_changed`（已实现）、`realtime_text`/`final_text`（已实现，实时转写桥接用）、`asr_result`（已实现，文件转写广播）。
- 边界：端口被占用时换端口并警告；客户端异常不影响服务端。

### 3.5 web/server.py【已实现（部分）】

- 类 `WebServer`（FastAPI），后台线程 + uvicorn 启动，`host=127.0.0.1`，`port=ipc.port+1=19531`。
- 已实现路由：`/`、`/api/status`、`/api/config`（GET/POST）、`/api/wakewords`（GET）、`/api/wakewords/{name}`（DELETE）、`/api/wakewords/toggle`（POST，启用/停用唤醒词）、`/ws/train`（WebSocket 添加）、`POST /api/transcribe`（文件转写）、`WS /ws/asr`（实时转写桥接）。
- **契约实现细节（与需求文档 §3.1 对齐）**：
  - `GET /api/status`：`get_status()` 返回 `running`/`is_processing`/`mic`/`wake_words`/`last_detection`/`history`/`listen_state`/`dropped_frames` 八字段（`_listener is None` 时回退 `{"running": false, "mic": null, "last_detection": null, "listen_state": "idle"}`）。`listen_state` 由 §2.6 实现。
  - `GET /api/wakewords`：返回对象 `{"wake_words":[{name, active}]}`（注意是对象包裹数组，非裸数组），数据来自 `_wakewords_for_api()` 读取 `wakewords_state.json`（权威状态文件），支持 `active` 启停状态。
- **`POST /api/transcribe`（已实现）**：`__init__` 注入 `asr` 参数（`OfflineASR` 或 `None`）。错误码与需求 §3.1 严格对齐：
  - `asr=None`（识别引擎未就绪，模型加载失败）→ **503**；
  - 读取/解码上传文件失败（文件损坏、格式合法但解码异常）→ **400**；
  - 非 MP3/WAV（按扩展名 + `content-type` 判定）→ **415**；
  - 单文件 > 25 MB（26214400 字节）→ **413**；
  - `preprocess` / `source` / `keep` 取值非法 → **422**。
  > 注意：此前把"解码失败"误写为 415、"格式不支持"与之混淆，现按需求校正为 400（解码）/ 415（格式）。

  - 调用 `asr.transcribe_bytes(raw, preprocess, source, keep)`，成功返回 `{text, duration, segments, preprocess_applied}`（对齐需求 §3.1，`preprocess_applied` 回显实际生效级别 `none`/`l0`/`l0+l1`）。
  - 校验顺序固定：**格式（扩展名/content-type）→ 大小（25MB）→ 读取解码 → 预处理 → ASR**，避免先读大文件才报错。
  - 完成转写后若 `source=service` 且 `keep=true`，落盘原始文件到 `uploads/<yyyy-mm-dd>/<source>_<timestamp>_<原文件名>`（详见 §3.6「文件保存策略」）；`keep=false`（默认）不写盘，转写结束即清理临时文件。保存失败仅打 `warning`，**不阻塞**转写结果返回。
  - 成功响应后广播 IPC `asr_result`（`wake_word=null`，因文件转写无唤醒词）。
- **`WS /ws/asr`（已实现，需求 §3.1 形态 B）**：通过 `self._ipc.subscribe(_on_event)` 订阅 IPC 广播，用 `asyncio.run_coroutine_threadsafe` 把事件跨线程调度到 WS 所在事件循环发送。映射关系：
  - IPC `realtime_text` → WS `asr_partial`（`text`/`wake_word`/`timestamp`）
  - IPC `final_text` → WS `asr_result`（`text`/`wake_word=null`/`timestamp`）
  - IPC `asr_result` → WS `asr_result`（`text`/`wake_word`/`duration_seconds`/`timestamp`）
  - IPC `wakeword_detected` → WS `wakeword`（`wake_word`/`timestamp`）
  - 注意：WebServer 先创建、`ipc` 后启动，故 `main.py` 在 IPC 启动后调用 `web_server.set_ipc(self._ipc)` 回填，否则订阅被跳过。

### 3.6 语音识别引擎（asr/）【已实现】

新增 `asr/engine.py`、`asr/offline.py`、`asr/preprocess.py`，实现「一份模型、多场景共用」：

- `ASREngine`：整个程序唯一实例，加载 `OnlineRecognizer`（`from_transducer`），持有 miniaudio 解码与串行锁（`threading.Lock`，同一时刻只一个转写任务）。
  - `transcribe_bytes(raw: bytes, preprocess: str = 'auto', source: str = 'web', keep: bool = False, original_name: str = 'unknown') → dict`：
    1. **解码**：miniaudio（或 soundfile）解码为 PCM，失败抛 `DecodeError`（→ 上层映射 400）；
    2. **预处理**：送 `asr/preprocess.py`（见 §3.7），按 `preprocess` 级别执行 L0/L1，返回 `(pcm, applied_level)`；
    3. **分块喂帧**：重采样 16kHz 单声道 → 分块（0.5s/块）→ 循环解码 → 返回 `{text, duration, segments, preprocess_applied}`；
    4. **落盘**：若 `keep=True`，在解码完成后、返回前，将原始 `raw` 保存至 `uploads/`（见下方「文件保存策略」）。
  - `create_stream()`：为实时转写预埋（返回独立 sherpa-onnx stream 实例；实时路径**不**走预处理层，见 §3.7 边界）。
- `OfflineASR`：薄封装，不持有模型，委托 `ASREngine.transcribe_bytes`；`transcribe_bytes(raw, preprocess, source, keep, original_name) → {text, duration, segments, preprocess_applied}` 对齐需求 §3.1。
- **标点恢复**：`ASREngine` 加载 `models/punct-zh/model.onnx`（sherpa-onnx `OfflinePunctuation`，CT-Transformer 架构），对转写结果自动补回标点。缺失/加载失败/推理异常时降级为无标点输出（原样返回），不阻断 ASR 主链路。`add_punctuation(text)` 在文件转写（`_do_transcribe`）和实时转写（`_finalize_listening`）的最终文本阶段各调用一次。
- **热词文件生成**：`_build_hotwords_file()` 从唤醒词权威状态文件（`wakewords_state.json`）提取 `active=true` 的唤醒词，去除标点空白后写入 `models/hotwords.txt`（每行一个词）。有热词时 `OnlineRecognizer` 使用 `modified_beam_search` 解码（热词偏置加在 logits 上，`hotwords_score` 默认 2.0）；无热词时回退 `greedy_search` 避免性能退化。增删唤醒词后通过 `reload_hotwords()` 双缓冲原子替换 recognizer（无活跃 stream 时执行）。
- **主流程保护**：`main.py` 用 `try/except` 包住引擎创建，失败仅记日志，`asr=None` 不崩程序（7×24 主链路优先）。

**文件保存策略（默认即弃 + `keep` 显式落盘）【已实现】**：

- 落盘函数 `save_upload(raw: bytes, source: str, original_name: str) → Optional[path]`：写入 `uploads/<yyyy-mm-dd>/<source>_<timestamp>_<原文件名>`（`<yyyy-mm-dd>` 取当前日期；`source` 为请求中的 `web`/`service`）。保存的是**转写前的原始 `raw`**，保证可复跑。
- `keep=false`（默认）不写盘，临时文件转写结束即清理；`keep=true` 仅影响"是否保存原始文件"，不改变 ASR 与预处理行为。
- **保留期清理**：`uploads/` 下文件固定保留 **30 天**。清理采用简单实现：
  - **启动期一次性扫描**：程序启动时遍历 `uploads/` 各日期子目录，删除超过 30 天的文件；
  - **每天定时扫描**：启动后注册一个每日定时器（如 `threading.Timer` 递归，或轻量调度），每日固定时刻再扫一次，删除过期文件。避免引入 `APScheduler` 等重依赖。
- 保存失败（磁盘满 / 无权限 / 目录不可写）仅打 `warning` 并记日志，**不阻塞**转写结果返回；返回体照常含 `text` 等字段。
- 隐私约束：文件落在本地 `uploads/`，仅 `127.0.0.1` 可达，不外传。

### 3.7 音频预处理层（asr/preprocess.py）【已实现】

仅作用于**文件转写**（REQ-2.3），**不进入实时转写**（REQ-2.2）路径——实时路径维持低延迟、低占用的定位（见需求 §2.3 约束说明）。处理顺序固定为：`解码 → L0 归一 → [L1 噪声自适应] → 分块送 ASR`。

新增 `asr/preprocess.py`，对外暴露：

- `preprocess(pcm: np.ndarray, sr: int, level: str) → tuple[np.ndarray, str]`：按 `level` 执行分级预处理，返回 `(处理后_pcm, 实际生效级别字符串)`（`none`/`l0`/`l0+l1`）。实际生效级别用于回填响应 `preprocess_applied`。

**分级实现：**

- **L0 基础归一（默认开启，几乎无副作用，不依赖噪声判定）**：
  - 多声道 → 下混单声道（或取能量更强声道）；
  - 重采样到模型要求的 **16kHz**（miniaudio / soundfile 完成）；
  - 音量归一（peak / RMS 归一化，防止过响削波或过小）；
  - 首尾长静音裁剪（阈值判定，省 ASR 算力）。
  - L0 始终执行（`level` 为 `none` 时除外）。

- **L1 轻量降噪（噪声自适应开启）**：
  - 针对稳态噪声（底噪、电路哼声、电台 BGM 底噪），采用谱减法 / RNNoise / WebRTC NS 等轻量算法之一。
  - **算法选型暂不固定**：保持「优先复用现有依赖、自适应选择」策略——实现时按可用依赖（miniaudio / soundfile / 可选 `noisereduce` 或 `webrtc` 小库）择优启用，不引入额外训练 / 大模型。
  - **自适应触发**：先对音频做能量 / 频谱特征分析（如噪声占比、信噪比估计），仅当判定"噪声占比高"才启用 L1；干净输入直接跳过，避免过度降噪削掉语音辅音反而更差。`level='l0l1'` 时强制开启，跳过自适应判定。
  - 依赖缺失时跳过 L1，不阻塞主流程。

- **L2（保留位，默认关闭）**：去混响 / 带宽修复，仅极端场景手动开启；本版不实现，预留扩展接口。

**降级与容错**：预处理任一级失败或依赖不可用时**降级为跳过该级、直接送 ASR**，仅打 `warning` 日志，不中断主流程；仅当解码本身失败才返回 `400`（见 §3.5 / 需求 §3.1）。

**依赖清单（可选，按需安装）**：`noisereduce`、`webrtc`（轻量降噪小库）；基础依赖 `miniaudio` / `soundfile` 已在主技术栈内。

---

## 4. 主流程（main.py）【已实现（部分）】

- `WakeFlowListener`：加载配置 → 初始化日志 → 启动 Web 后台 → `_init_modules()`（检测器 + IPC + 音频捕获）→ 主循环。
- 主循环：从队列取帧 → `_maybe_reload_hotwords()`（空闲时热词热更新，不打断聆听）→ 若 `listening` 则喂 ASR `feed_stream` 并广播 `realtime_text`、检查静音回落 → `detector.process(frame)` → 命中且 `idle` 则 `_on_wakeword_detected()`（广播、取缓冲、建 `_asr_stream`、记录历史、重置）。
- 处理期间仍持续喂帧给检测器，仅不响应命中，避免漏检（冷却期防重触发）。
- **已落地两状态机（方案 A，§2.2）**：唤醒后进入 `listening`（`_set_listen_state` 广播 `state_changed`、建设 `_asr_stream`），主循环持续喂帧做实时转写；回落统一走 `_fallback_to_idle()`（静音 ≥ 2s 且展示 ≥ 0.8s，或聆听绝对超时 ≥ 30s——高底噪环境兜底），回落时 `_finalize_listening()` 广播 `final_text`、重置状态并 `detector.reset()` 清除 KWS 残留（FIX-03/04）。冷却期（3s）在 `listening` 期间暂停计时。

---

## 5. 配置结构与修复后状态【已实现】

> 本节承接 2026-07-10 录音转文字配置精简方案，并反映 2026-08 缺陷修复（见 §7 修复记录）。

现行 `config.yaml` 为**全量模板**（`audio` / `buffer` / `sherpa.*` / `wake_word` / `ipc` / `logging` + 设置页 UI 字段），缺失字段由 `utils/config.py` 的 `DEFAULT_CONFIG` 自动补全。相比精简方案，修复后恢复/新增以下可配项：

- `wake_word.threshold`（默认 0.25）：KWS 检测阈值。设置页 `sensitivity`（1-10）经 `web/server.py _sensitivity_to_threshold` 映射写入（1→0.50，10→0.10），保存时通过 `WakeWordDetector.set_threshold()` 热更新生效——不再固化常量。
- `audio.device`（默认 null）：麦克风设备索引。设置页 `microphone`（设备名）保存时由服务端解析为索引写入；null 表示自动探测。
- `audio.autosave_default`（默认 false）：`/api/transcribe` 未显式传 `keep` 时的默认落盘行为（对应设置页 `autosave` 开关）。
- `language` / `sensitivity` / `autosave` / `microphone`：设置页 UI 字段，透传存储；`language` 仍为预留参数（模型固定中文）。

**配置更新安全（FIX-01）**：`POST /api/config` 采用**白名单 deep-merge**（`utils/config.py merge_config_update`），绝不整体替换——历史版本整体替换曾导致 `buffer` 等运行时键丢失、唤醒链路 KeyError 静默失效。具体接线：
- `sensitivity`（UI 1-10）→ `_sensitivity_to_threshold()` 映射为 `wake_word.threshold`（1→0.50，10→0.10，线性），保存后立即调用 `WakeWordDetector.set_threshold()` 热更新（重建 spotter）；
- `microphone`（设备名）→ `_resolve_microphone_device()` 解析为 `audio.device`（整数索引），设备变更需重启音频捕获生效；
- `autosave`（布尔）→ `audio.autosave_default`，控制 `/api/transcribe` 未显式传 `keep` 时的默认落盘行为；
- 白名单 `CONFIG_UPDATE_ALLOWED_KEYS` 拒绝未知键，防任意环境污染。

**监听状态相关常量（固定不配置化）**：
- `SILENCE_FALLBACK_SECONDS = 2.0`（静音回落阈值，连续静音 ≥ 2s 回落 idle）；
- `LISTENING_MIN_DISPLAY_SECONDS = 0.8`（聆听中最短展示 0.8s）；
- `MAX_LISTENING_SECONDS = 30.0`（聆听绝对超时兜底，防高底噪环境状态机卡死）；
- 人声判定为**自适应底噪基线**（缓冲帧 RMS 低分位 × 2.5，下限 160），不引入 VAD 模型。

---

## 6. 模型与部署

### 6.1 模型文件（下载，不入库）

```
models/
├── kws-zipformer-zh-en/        # ~3M 参数，~5MB，KWS
├── asr-zipformer-zh-int8/      # ~160MB，ASR（zipformer-large）
└── keywords.txt                # 用户自定义唤醒词
```

下载参考（早期方案已给出 wget 命令，略）：KWS 与 ASR 模型均来自 sherpa-onnx GitHub Release。

### 6.2 部署（Windows 服务）

- 使用 NSSM 将 `python main.py` 注册为服务，开机自启、崩溃重启。
- 程序内部只关注业务异常，进程守护交给 NSSM。

---

## 7. 实现进度对照

| 模块 / 功能 | 设计条款 | 代码状态 | 说明 |
|:------------|:---------|:---------|:-----|
| `wakeword/detector.py`（sherpa-onnx KWS） | §3.3 | ✅ 已实现 | 用 pypinyin，fp32 优先 |
| `audio/capture.py` | §3.1 | ✅ 已实现 | 80ms 帧、自动重连 |
| `utils/ipc.py` | §3.4 | ✅ 已实现 | 19530 广播 wakeword_detected |
| `web/server.py` 基础路由 | §3.5 | ✅ 已实现 | status/wakewords/toggle/ws/train |
| `main.py` 两分支主循环 | §4 | ✅ 已实现 | 检测→取缓冲→重置 |
| `asr/engine.py` + `asr/offline.py` | §3.6 | ✅ 已实现 | `transcribe_bytes(raw, preprocess, source, keep)` 落地 |
| `asr/preprocess.py` 预处理层（L0/L1/L2） | §3.7 | ✅ 已实现 | 仅作用于文件转写；L1 噪声自适应 |
| `uploads/` 落盘 + 30 天清理任务 | §3.6 | ✅ 已实现 | 默认即弃；启动扫描 + 每日定时（`init_uploads_cleanup`） |
| `POST /api/transcribe` + 转写卡片 | §3.5 | ✅ 已实现 | 注入 asr；错误码对齐 400/413/415/422/503 |
| `WS /ws/asr` 实时桥接 | §3.5、§3.1 | ✅ 已实现 | IPC `realtime_text`/`final_text`/`asr_result`/`wakeword_detected` → WS 事件 |
| 实时转写两状态机（方案 A） | §2.2 | ✅ 已实现 | main.py 接入 ASR；`_asr_stream` + `_finalize_listening`；聆听中暂停冷却期 |
| 监听状态指示 `listen_state` + `state_changed` | §2.2、§2.6 | ✅ 已实现 | status 含 listen_state；`_set_listen_state` 广播 state_changed |
| 配置深化（threshold/device/autosave 可配，白名单 deep-merge） | §5 | ✅ 已修复 | 修复计划 FIX-01/05/11，见 docs/审查与修复/修复计划.md |
| 热词热更新（增删唤醒词后联动 ASR 热词，不依赖重启） | §3.3 | ✅ 已修复 | FIX-06/09：双缓冲原子替换 recognizer，主循环空闲时执行 |
| 状态机健壮性（自适应底噪基线 + 30s 绝对超时 + 回落 reset KWS） | §2.2 | ✅ 已修复 | FIX-03/04：`_fallback_to_idle()` 统一回落 |
| 监听数据丢帧可观测 | §2.2 | ✅ 已修复 | FIX-08：`_dropped_frames` 计数，心跳/status 暴露 |
| 幻影配置 UI 接线（sensitivity→阈值、microphone→设备、autosave→keep） | §5 | ✅ 已修复 | FIX-05：`set_threshold()` 热更新 + 设备名解析 |
| 上传安全（流式计数 + 文件名消毒 + 日志脱敏） | §3.5 | ✅ 已修复 | FIX-10/22/23 |
| 并发安全（IPC 锁 + 全局锁归实例 + stream→recognizer 快照） | §3.4 | ✅ 已修复 | FIX-07/17/06 |

---

## 8. 已知限制与风险

| 项                   | 说明                                                             |
| :------------------ | :------------------------------------------------------------- |
| int8 模型 Windows 兼容性 | 已用 fp32 优先策略规避；如 fp32 不可用再回退                                   |
| 唤醒词拼音覆盖             | 极生僻字/不常见拼音组合可能无法正确转换，需 `_PINYIN_TONE_OVERRIDES` 纠正             |
| 音频格式                | 规划仅支持 MP3/WAV（miniaudio）；m4a/flac 需后续引入 ffmpeg                 |
| 长音频转写影响唤醒           | 串行锁 + 分块喂数据 + 转写跑在 FastAPI 线程池（与主循环线程分离）规避                     |
| 内存泄漏（长时间运行）         | 集成测试阶段验证内存曲线，重点检查 stream 创建/销毁                                 |
| 单核 CPU 上限           | KWS ~5–10% + ASR ~10–20%，合计 ≤20%                               |
| 预处理依赖缺失             | L1 降噪依赖（`noisereduce`/`webrtc`）未安装时自动跳过 L1，降级打 `warning`，不阻塞转写 |
| `uploads/` 磁盘增长     | 仅 `keep=true` 落盘，30 天清理任务（启动扫描 + 每日定时）控制上限；保存失败仅告警不阻塞          |

---

## 9. 相关文件索引

- 需求文档：`../产品规格/speechflow-需求文档.md`
- KWS 预训练模型：https://k2-fsa.github.io/sherpa/onnx/kws/pretrained_models/index.html
- ASR 预训练模型：https://k2-fsa.github.io/sherpa/onnx/pretrained_models/index.html
- miniaudio：https://github.com/irmen/pyminiaudio
- sherpa-onnx 流式识别示例：https://github.com/k2-fsa/sherpa-onnx/blob/master/python-api-examples/speech-recognition-from-microphone-with-endpoint-detection.py

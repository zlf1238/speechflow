---
tags:
  - 项目工程
  - 需求
aliases:
  - 需求文档
created: 2026-07-10
---

# speechflow 需求文档（产品规格）

> 维护状态：现行权威版本（整合自 2026-06-17、2026-07-09 两份旧需求文档）
> 最后更新：2026-07-10

---

## 0. 本文档边界（重要）

本仓库文档体系中，需求文档与技术设计文档的职责严格分开：

| 文档 | 视角 | 回答的问题 | 包含 | 不包含 |
|:-----|:-----|:-----------|:-----|:-------|
| **本需求文档** | 产品 / 用户 | 系统**应该做什么**、对外**契约是什么** | 功能需求、用户操作流程、HTTP/IPC 接口字段、资源约束、范围 | 代码、类名、算法、状态机、文件清单、实施步骤 |
| **技术设计文档**（`../技术设计/speechflow-技术设计文档.md`） | 工程 | 系统**内部怎么做**、模块如何协作 | 组件图、状态机、类/函数签名、关键决策、配置/模型/部署、实施步骤 | 用户故事、操作流程图、对外契约的业务语义 |

**边界判定准则：**

- 凡是「对用户或外部系统可见的行为与契约」→ 写在本需求文档。
- 凡是「系统内部模块如何协作、用什么算法/类/库实现」→ 写在技术设计文档。
- HTTP API、IPC 事件的**字段与含义**属于对外契约，只在本需求文档定义；技术设计文档只说明「由哪个模块、以何种方式实现该契约」，不重新定义业务语义。
- 需求文档不含代码片段、不含「删哪个文件」；技术设计文档不含「用户故事」「操作截图流程」。

> 文中标注【已实现】的功能为当前代码已落地；标注【规划中】的为已设计但尚未实现，详见技术设计文档第 7 节「实现进度」。

---

## 0.1 术语说明

文档中出现的英文术语，按「范围 / 技术 / 角色 / 缩写」分类解释，避免歧义。

### 通信相关（范围 / 技术 / 角色）

- **IPC（Inter-Process Communication，进程间通信）**：指**同一台电脑上两个独立进程之间传数据**这一事实与目标，不是某种具体技术。它是一顶「帽子」，下面可以是管道、共享内存、消息队列，也可以是本机 TCP。本项目用「本机 TCP」来实现 IPC——所以文档称其为 IPC，强调的是「主程序与外部 UI 是两个解耦的进程」，而非 TCP 本身叫 IPC。
- **TCP（Transmission Control Protocol，传输控制协议）**：一种可靠的传输协议，有固定角色划分——**服务端**被动等连接（`bind`/`listen`/`accept`，可同时服务多个客户端），**客户端**主动去连。本项目 IPC 在 `127.0.0.1:19530` 上是一个 TCP 服务端。
- **loopback / `127.0.0.1`**：本机回环地址，绑定它的服务**只在当前电脑内部可达，外部网络访问不到**，因此安全。本项目的 IPC 与 Web 均绑此地址。
- **广播（broadcast，此处指一对多推送）**：一条消息同时发给所有连上的客户端。本项目 IPC 的 `broadcast()` 即遍历所有连接写入同一份 JSON（单向、服务端→客户端）。
- **WebSocket**：一种浏览器也能用的双向实时通信协议（基于 TCP）。浏览器**不能直接连裸 TCP**，所以若要给网页推实时事件，需由中间层（如 Java 后端）把 TCP 广播桥接成 WebSocket。本项目 Web 后台已用 `/ws/train`（WebSocket 添加唤醒词）；事件广播目前只走 TCP IPC，未桥接 WebSocket。
- **HTTP（HyperText Transfer Protocol）**：网页请求/响应协议。本项目 Web 管理后台（`127.0.0.1:19531`）即 HTTP 服务（见 §3.1）。

### 语音相关缩写

- **KWS（Keyword Spotting，唤醒词检测）**：检测麦克风里是否出现预设唤醒词（如「你好小飞」）。本项目用 sherpa-onnx 的 `KeywordSpotter` 实现（§2.1）。方案选型见 [唤醒词专题](../对外讲解/04-唤醒词专题.md)。
- **ASR（Automatic Speech Recognition，自动语音识别）**：把语音转成文字。本项目规划用 sherpa-onnx 的 `OnlineRecognizer` 实现（§2.2、§2.3）。
- **VAD（Voice Activity Detection，语音活动检测）**：判断一段音频里有没有人声。早期方案用过 Silero VAD，现行方案改用 sherpa-onnx 内置 Endpoint 检测（见技术设计文档 §1.3）。本需求 §2.6 规定「人声判定用轻量方式，不引入额外 VAD 模型」。
- **Endpoint（端点 / 句末检测）**：sherpa-onnx 内置的「说话是否结束」判定机制，连续静音即视为一句话说完。是 VAD 的一种具体实现。

### 音频格式

- **WAV / MP3**：两种常见音频文件格式。本项目规划支持二者上传转写（§2.3），内部用 `miniaudio` 纯 Python 解码，不引入 ffmpeg。

---

## 1. 项目概述

speechflow 是一个在 **Windows 台式机（纯 CPU）** 上 **7×24 小时运行**的后台程序，核心工作分两步：

1. **一直监听麦克风**，听到预设的「唤醒词」（如「你好小飞」）时触发动作；
2. **把听到的语音转成文字**，支持两种方式：
   - **唤醒后实时语音转文字（唤醒后）**：唤醒后对着麦克风说话，实时转成文字（【已实现】，见 §2.2）；
   - **录音文件转文字（Web 上传）**：在 Web 管理页面上传录音文件（MP3 / WAV），由程序转成文字（【已实现】，见 §2.3）。

用户通过浏览器打开管理后台（`http://127.0.0.1:19531`）查看运行状态、管理唤醒词、上传录音文件转写。管理后台实时显示系统的**监听状态指示**（监听中 / 聆听中，见 §2.6），让用户随时知道程序是在等唤醒还是正在听自己说话。

**技术栈（现行）：** 统一使用 `sherpa-onnx` 实现中文唤醒词检测（KWS）与语音识别（ASR）。早期基于 OpenWakeWord + Silero VAD 的方案已废弃。唤醒词方案的详细选型背景见 [唤醒词专题](../对外讲解/04-唤醒词专题.md)。

**与外部系统的关系：** 通过本地 TCP/IPC 向外部 UI 进程广播事件（唤醒命中、识别结果）。UI 进程是独立项目，本程序不依赖其存在，无 UI 也可独立运行。

---

## 2. 功能需求

### 2.1 自定义中文唤醒词【已实现】

<!-- wiki-meta: id=REQ-2.1 | status=implemented | source=wakeword/detector.py,web/server.py | links=AC-2.1.1,AC-2.1.2 -->
<!-- 使用场景：用户想用自定义中文词（如"你好小飞"）唤醒系统，无需录音训练。 -->
<!-- 行为边界：唤醒词仅文本配置(keywords.txt)；命中后进入冷却期(默认3s)，仅作用于KWS不作用于ASR。 -->

**用户能做什么：**

- 在 Web 管理页面上添加或删除唤醒词（输入中文即可，无需录音训练）；
- 唤醒词保存在 `models/keywords.txt` 文本文件中，添加后立即生效；
- 当麦克风捕捉到唤醒词时，系统记录这条检测事件（命中时间、唤醒词）。

**系统行为：**

- 检测到唤醒词后进入冷却期（默认 3 秒），期间**仅忽略后续唤醒词命中**（避免连续误报），但**不影响唤醒后的说话内容**——冷却期只作用于 KWS（唤醒词检测），不作用于 ASR（语音识别，见 §2.2）。即唤醒后说出的指令（如「打开空调」）由 ASR 正常识别，不会被冷却期吞掉；
- 灵敏度（检测阈值）、关键词加权分数、冷却时长**当前在 `config.yaml` 中可配置**（技术设计文档第 5 节说明后续计划将其固化为代码内部固定值）；
- 检测到唤醒词时通过内部消息通道广播 `wakeword_detected` 事件（见 §3.2）。

> **冷却期与聆听中的关系（已决项，方案 A 已落地）**：冷却期（3s）与聆听中静音回落（2s）是两个独立计时器。采用方案 A——进入聆听中期间暂停冷却期计时，回落完全由「连续静音 ≥ 2 秒（且最短展示 ≥ 0.8 秒）」决定，避免用户唤醒后思考超过 2 秒的指令丢失。详见 §2.6 状态转移。

**资源预期（KWS）：**

- 唤醒检测模型约 5MB（~3M 参数），运行时内存占用小；
- 推理延迟约 10–30 毫秒/帧，CPU 占用约 5–10%（单核）。

---

### 2.2 实时语音转文字（唤醒后）【已实现】

<!-- wiki-meta: id=REQ-2.2 | status=implemented | source=main.py(_on_wakeword_detected/_main_loop/_finalize_listening),web/server.py(/ws/asr),asr/engine.py(feed_stream/finalize_stream) | links=AC-2.2.1,REQ-2.4,REQ-2.6 -->
<!-- 使用场景：唤醒后用户连续说话，系统实时把语音转成文字并呈现在Web页。 -->
<!-- 行为边界：唤醒前3s缓冲+唤醒后持续音频一并送ASR；流式逐字(asr_partial)；静音判定结束；最终广播asr_result。 -->
<!-- 呈现：形态B——聆听中指示灯旁实时显示逐字结果，结束后沉淀到「💬 实时转写」历史卡片；不涵盖REQ-2.3(文件转写自有展示)。 -->
<!-- 推送：WS /ws/asr 流式推送；事件设计预留llm扩展位(后续对接LLM时复用同一通道)。 -->

> 状态：已实现。唤醒后进入 `listening` 状态，主循环持续把音频帧喂给实时 ASR stream，产生增量文本经 IPC `realtime_text` 桥接为 `WS /ws/asr` 的 `asr_partial`；静音回落 `idle` 时 `_finalize_listening()` 广播 IPC `final_text` 并桥接为 `asr_result`。

唤醒词触发后，系统进入「录音转写」状态：

- 将唤醒前 3 秒的缓冲音频 + 唤醒后的持续音频，一并送入识别引擎（main.py 建设独立 ASR stream，`feed_stream` 预喂缓冲、`_main_loop` 持续喂后续帧）；
- **流式逐字输出**：识别引擎（sherpa-onnx streaming ASR）每解码出增量文字，经 IPC `realtime_text` 事件广播，由 `WS /ws/asr` 桥接为 `asr_partial` 事件推给前端，前端边听边显，不必等整句结束；
- 自动判断用户何时说完（连续静音 ≥ 2 秒，且最短展示 ≥ 0.8 秒后，由 `_finalize_listening()` 判定结束）；
- 说话结束后输出完整文字，通过 IPC 广播 `final_text` 事件，并由 `WS /ws/asr` 桥接为 `asr_result` 事件（字段定义见 §3.2）；
- 识别完成后回到待唤醒状态（`idle`）。
- **热词偏置（同音字纠错）**：唤醒词列表自动联动 ASR 热词文件（`hotwords.txt`），转写时对唤醒词加分（`hotwords_score=2.0`），纠正如「小新→小心」的同音字误识；增删唤醒词后热词自动更新，无需重启。
- **标点恢复**：转写结果经 CT-Transformer 标点模型（`models/punct-zh`）自动补回标点；模型缺失或加载失败时降级为无标点输出，不阻断识别。

**Web 页呈现（形态 B，本次需求核心）：**

- 识别文字**不单独开一个大卡片**，而是叠加在 REQ-2.6 的「聆听中」生命体征旁：**聆听中期间，状态灯下方实时显示当前这句话的逐字结果**（`asr_partial` 驱动），让用户直观看到「系统在听、且在正确识别」；
- 一句话结束后（静音回落或 `asr_result`），该句文字**沉淀到「💬 实时转写」历史卡片**（见 REQ-2.4），可滚动回溯；新句在聆听中再次实时显示；
- 呈现层只消费 `WS /ws/asr` 推送，不轮询 `/api/status`（识别文字不入 status 轮询响应，避免高频字段拖慢状态查询）；
- **本需求仅覆盖麦克风实时转写（REQ-2.2）的呈现**，不涵盖 REQ-2.3 录音文件转写的展示——2.3 走自己的「🎙️ 录音转文字」卡片与上传响应，二者共享后端 ASR 引擎但前端入口与展示相互独立。

**推送通道设计（为后续对接 LLM 预留）：**

- 统一走 `WS /ws/asr` 单通道，事件类型用 `event` 字段区分（`asr_partial` / `asr_result` / 后续 `llm_token` 等）；
- 事件体预留 `session_id`、`wake_word`、`seq` 等关联字段，使后续接入 LLM（如把转写文字送入对话模型、把 `llm_token` 流式回显到同一区域）时**复用同一 WebSocket、无需新增通道**；
- 前端按 `session_id` 归并同一轮对话的 asr/llm 流，按 `seq` 排序去重。

---

### 2.3 录音文件转文字（Web 上传）【已实现】

<!-- wiki-meta: id=REQ-2.3 | status=implemented | source=web/server.py(POST /api/transcribe),asr/engine.py(transcribe_bytes),asr/preprocess.py | links=AC-2.3.1 -->
<!-- 使用场景：用户在Web后台上传录音文件(MP3/WAV)，得到文字稿。 -->
<!-- 行为边界：仅MP3/WAV(miniaudio解码)；单文件≤25MB；同一时刻单任务；不与麦克风唤醒互相阻塞。 -->
<!-- 校验顺序：先查格式(扩展名/content-type)→再查大小→再解码，避免先读大文件才报错。 -->

> 状态：已实现。`asr/engine.py` 提供 `transcribe_bytes()`，`POST /api/transcribe` 已落地，错误码 415/413/400/422/503 严格对齐下方契约。

**用户能做什么：**

- 在 Web 管理后台找到「🎙️ 录音转文字」卡片；
- 选择本地 `.wav` 或 `.mp3` 音频文件（**仅这两种格式**，单文件**不超过 25 MB**）；
- 点击「开始转写」，等待完成后页面显示识别出的文字；
- 若文件格式不支持或超过大小上限，页面给出明确错误提示（不发起转写）。

**用户操作流程：**

1. 打开管理后台，找到「🎙️ 录音转文字」卡片；
2. 点击「选择文件」→ 选一个 `.wav` 或 `.mp3` 文件；
3. 点击「▶ 开始转写」按钮；
4. 等待几秒到几分钟（取决于音频长度），按钮显示加载状态；
5. 转写完成后，页面下方显示识别出的文字。

**接口契约：** 见 §3.1（POST /api/transcribe）。

**系统行为：**

- **仅支持 MP3 和 WAV 两种格式**，内部自动解码；非这两种格式一律拒绝（返回 415，见 §3.1），不尝试解码；
- **单文件大小上限 25 MB**（约 25 分钟音频，按单声道 WAV 估算，覆盖绝大多数上传场景；上传文件可为任意采样率，由 L0 预处理重采样至模型要求的 16kHz，见下文「音频预处理」）；超限直接拒绝（返回 413，见 §3.1），不读取文件内容；
- **校验顺序**：先按扩展名 / `content-type` 判定格式 → 再判定大小是否超限 → 通过后才读取并解码，避免「先把大文件读进内存再报错」造成的内存与耗时浪费；
- 大文件分块处理，不会因一次性加载导致内存峰值；
- 同一时刻只处理一个转写任务（上传操作非高频场景，排队即可）；
- 文件转写与麦克风唤醒互不影响——即使正在转写长音频，唤醒词仍能被检测到；
- **原始录音文件默认不保存**（用完即弃）：转写完成后不落盘，仅返回文字，系统不保留用户录音副本。若调用方需留存原始文件（如外部 service 归档复核），须显式传 `keep=true`，系统将其保存至 `uploads/` 并按固定保留期（30 天）清理——详见 §3.1「文件保存策略」。Web 管理后台的 `autosave` 开关可控制 `keep` 的默认值（设置页 → `POST /api/config` → `audio.autosave_default`）。

**音频预处理（增强层，仅作用于本需求 / 文件转写）：**

文件来源复杂（如调频广播录音：带背景音乐、他人声、响度处理、编解码损伤），直接送 ASR 识别率会明显下降。因此在「解码」与「送 ASR」之间插入一层**可选预处理**，分级启用：

- **L0 基础归一（默认开启，几乎无副作用）**：多声道→取人声清晰声道或下混单声；重采样到模型要求的 16kHz；音量归一（peak/RMS 归一化，防止削波段过响或过小）；首尾长静音裁剪（省 ASR 算力）。L0 始终执行，不依赖噪声判定。
- **L1 轻量降噪（噪声自适应开启）**：针对稳态噪声（底噪、电路哼声、电台 BGM 底噪），采用谱减法 / RNNoise / WebRTC NS 等轻量算法。**自适应触发**——先对音频做能量/频谱特征分析，仅当判定"噪声占比高"才启用 L1，干净输入直接跳过，避免过度降噪削掉语音辅音反而更差。**不引入额外训练/大模型**，优先复用现有依赖（miniaudio / soundfile / 可选 `noisereduce` 或 `webrtc` 小库），契合"轻量"定位。
- **L2（增强级，默认关闭，见 §2.8）**：针对高噪声录音（如 FM 广播）的增强处理：带通滤波、深度学习降噪、脉冲噪声抑制。仅在增强链路（§2.7，`model=enhanced` 或 `auto` 判定高噪声）时启用；本版保留位，预留扩展。

**处理顺序（契约固定）**：`解码` → `L0 归一` → `[L1 噪声自适应]` → `分块送 ASR`。

**降级与容错**：预处理层失败或依赖不可用时**不阻塞主流程**——降级为"跳过该级、直接送 ASR"，仅打 `warning` 日志；仅当解码本身失败才返回 `400`（见 §3.1）。

**对外服务接口**：本转写能力不仅面向 Web 后台上传，也**提供 HTTP 接口供其他服务上传录音文件并获取文字**（接口定义与参数见 §3.1 `POST /api/transcribe`）。外部服务调用时可通过参数控制预处理级别。

> **约束取值说明：** 25 MB 与「仅 MP3/WAV」为产品固定约束，不暴露给用户配置。选 25 MB 是权衡「纯 CPU 单任务解码耗时」与「覆盖常见录音时长」的结果；后续如需支持更长音频，应改为「按时长切块的流式转写」而非放大单文件上限。预处理层仅作用于文件转写（REQ-2.3），**不进入实时转写（REQ-2.2）**——实时路径维持低延迟、低占用定位（见 §2.2）。

---

### 2.4 Web 管理后台【部分已实现】

| 页面/功能 | 说明 | 状态 |
|:----------|:-----|:-----|
| `/` 主页 | 显示运行状态、唤醒词列表、唤醒历史 | 已实现 |
| 唤醒词管理 | 弹窗/接口中添加（输入中文）、删除唤醒词 | 已实现 |
| `/api/status`、`/api/wakewords`、`/ws/train` | 状态查询、列表、WebSocket 添加 | 已实现 |
| 「🎙️ 录音转文字」卡片 + POST /api/transcribe | 上传录音文件并返回识别结果 | 已实现 |
| 「💬 实时转写」卡片 + WS /ws/asr | 聆听中实时显示逐字结果、沉淀转写历史（形态 B，见 REQ-2.2） | 已实现 |
| 顶部监听状态指示（监听中 / 聆听中） | 实时显示系统监听状态 | 已实现 |

**已移除（早期方案）的功能：**

- 「⚙️ 设置」卡片（检测阈值、关键词分数等高级调参项，计划回归为系统内置固定值，详见技术设计文档 §5）；
- 下游 HTTP 转发（本项目自做 ASR，不再依赖外部服务）。

---

### 2.5 内部消息广播（IPC）【已实现】

<!-- wiki-meta: id=REQ-2.5 | status=implemented | source=utils/ipc.py | links=AC-2.5.1 -->

系统内部通过本地消息通道广播事件，外部消费者（如独立的 UI 进程）可监听获取：

| 事件名 | 触发时机 | 携带字段 | 状态 |
|:-------|:---------|:---------|:-----|
| `wakeword_detected` | 检测到唤醒词 | `wake_word`（唤醒词文本）、`timestamp`（时间戳） | 已实现 |
| `state_changed` | 监听状态变化 | `state`（`idle`/`listening`）、`wake_word`（进入聆听中时携带唤醒词，否则 `null`）、`timestamp` | 已实现 |
| `realtime_text` | 流式中间结果（逐字） | `text`（累积文本）、`wake_word`（唤醒起始条携带）、`timestamp` | 已实现 |
| `final_text` | 一句话结束 | `text`（最终文本）、`timestamp` | 已实现 |
| `asr_result` | 文件转写完成 | `text`（识别文字）、`wake_word`（`null`）、`duration_seconds`（音频时长）、`timestamp` | 已实现 |
| `llm_token`（预留） | 后续对接 LLM 的流式回复 | `session_id`、`seq`、`text`、`is_final` | 预留 |

> 完整字段定义与示例见 §3.2。传输层、端口、消息格式等技术细节由技术设计文档定义；此处只规定事件**语义与字段**。

---

### 2.6 监听状态指示（二态生命体征）【已实现】

<!-- wiki-meta: id=REQ-2.6 | status=implemented | source=main.py(_listen_state/_set_listen_state/_main_loop),web/server.py(/api/status listen_state) | links=AC-2.6.1 -->
<!-- 使用场景：用户想要一个可见"生命体征"判断程序是否在听自己说话。 -->
<!-- 行为边界：idle/listening两态；聆听中最短展示0.8s；静音2s回落；人声判定用轻量能量检测不引入VAD模型。 -->

> 状态：已实现。main.py 维护 `_listen_state`（`idle`/`listening`），由 `_set_listen_state()` 广播 IPC `state_changed`，并对外经 `/api/status` 的 `listen_state` 字段与 `WS /ws/asr` 的 `wakeword` 事件暴露。

**解决的问题：** 系统唤醒后，用户无法判断程序到底「在不在听」。本功能给系统一个可见的「生命体征」，消除用户的不确定感。

**两个状态（对用户可见）：**

| 状态 | 取值 | 含义 | 进入时机 |
|:-----|:-----|:-----|:---------|
| 监听中 | `idle` | 系统在线，持续等待唤醒词 | 常态；以及「聆听中」超时回落 |
| 聆听中 | `listening` | 唤醒词已命中，正在听用户说话 | 唤醒词命中瞬间进入 |

**状态转移：**

```
[监听中 idle] --唤醒词命中--> [聆听中 listening]
[聆听中 listening] --连续静音 ≥ 2 秒（且最短展示 ≥ 0.8 秒）--> [监听中 idle]
```

**关键产品规则：**

- **「聆听中」最短展示 0.8 秒**：即使唤醒后立刻无声音（误触发），指示灯也至少亮 0.8 秒再回落，避免「鬼影闪烁」让用户不信任状态。
- **静音回落阈值默认 2 秒**：连续 2 秒检测不到人声即回落「监听中」。该值为产品固定常量，不暴露给用户设置（与配置精简策略一致，见技术设计文档 §5）。
- **人声判定用轻量方式（产品约束）**：判断「有没有人声」不得引入额外识别/VAD 模型，只能用轻量音频能量检测，以保证 7×24 低占用定位（技术实现细节见技术设计文档）。
- **冷却期与静音回落已对齐（方案 A 已落地）**：进入聆听中期间暂停冷却期计时，回落由「静音 2 秒」决定。方案 A 已落地到 main.py（line 331: "方案 A：listening 期间冷却期暂停"）。
- **聆听绝对超时兜底（30 秒）**：无论是否有声，`listening` 状态超过 30 秒强制回落 `idle`，防止高底噪环境下固定能量阈值判定"恒有声"导致状态机永不回落（唤醒一次系统失能）。
- 状态变化通过 `/api/status` 的 `listen_state` 字段（见 §3.1）与 IPC `state_changed` 事件（见 §3.2）对外暴露，Web 管理后台与外部 UI 进程共用同一份数据。

**用户感知示例：** 管理后台顶部状态灯：灰色「监听中」→ 命中后变绿色「聆听中」→ 用户说完静音 2 秒后回到灰色「监听中」。

---

### 2.7 高噪声 FM 广播录音增强转写【新增，规划中】

<!-- wiki-meta: id=REQ-2.7 | status=planned | links=AC-2.7.1,AC-2.7.2 -->
<!-- 使用场景：用户通过硬件设备录制调频广播（如90.8MHz），噪声很大，在Web后台上传录音文件进行转写。 -->
<!-- 行为边界：增强链路仅在文件转写路径可用；支持 auto/enhanced 模式；模型选择对外暴露 model 参数。 -->

> 状态：新增需求，规划中，尚未实现。本节定义产品行为与外部契约，内部实现方案见技术设计文档。

**解决的问题：** 现有 §2.3 录音文件转写提供的 L0+L1 预处理对调频广播（FM）等高噪声录音效果不足，噪声压制能力弱，导致 ASR 识别率大幅下降。需要更强的增强链路。

**与 §2.3 的关系：** 本需求是 §2.3 的**增强子链路**，不是替代。干净音频继续走标准链路（L0+L1+Zipformer），仅当上传文件为高噪声来源（如 FM 广播录音）时，用户可选择增强链路获得更好的识别效果。

**用户能做什么：**

- 在 Web 管理后台「🎙️ 录音转文字」卡片上传 FM 广播录音文件（MP3/WAV），与现有上传入口一致，无需额外入口；
- 上传时通过下拉菜单选择处理模式：
  - `auto`（默认）：由系统自动分析音频噪声水平，选择最佳链路（标准或增强）；
  - `enhanced`：强制使用增强链路（语音增强 + 鲁棒 ASR 引擎），适用于已知的高噪声场景；
  - `standard`：强制使用标准链路（现有 L0+L1+Zipformer），与 §2.3 行为一致；
- 上传完成后，页面显示识别文字，同时展示**实际生效的链路信息**（如 `"增强链路: 语音增强→Whisper large-v3"` 或 `"标准链路: L0+L1→Zipformer"`），让用户清楚当前结果使用了哪种处理方式；
- 对于同一份录音文件，用户可以切换模式重新转写，对比效果。

**系统行为：**

- **增强链路处理流程（固定顺序）：**

  ```
  音频解码 → L0 基础归一 → L1 轻量降噪 → L2 增强级（语音增强前端）→ 鲁棒 ASR 引擎 → 标点恢复
  ```

  - **L2 增强级**（与 §2.8 呼应）：
    - 带通滤波（300Hz–3.4kHz，匹配 FM 窄带语音主能量带）；
    - 深度学习降噪（如 DFSNet / RNNoise，抑制稳态与非稳态噪声）；
    - 脉冲噪声抑制（中值滤波，压制 FM 信号劣化导致的噼啪声/爆音）；
    - L2 仅在 `enhanced` 或 `auto` 判定为高噪声时启用；干净音频跳过，不做无损处理。
  - **鲁棒 ASR 引擎**：引入对噪声鲁棒的 ASR 模型（如 Whisper large-v3 / Paraformer 噪声鲁棒版）作为增强链路的识别后端，与现有 Zipformer 并存。增强链路使用此引擎，标准链路继续使用 Zipformer。

- **自适应链路选择（`auto` 模式）：**
  - 对解码后的音频做噪声分析（信噪比 SNR 估计、噪声功率谱密度估计）；
  - SNR 低于阈值（如 < 15dB）或噪声特征匹配 FM 广播模式时，自动选择增强链路；
  - 判定结果在响应中通过 `preprocess_applied` 字段扩展上报（如 `"enhanced: L2→whisper"`）。

- **模型热切换**：两种 ASR 引擎（Zipformer / Whisper）在程序启动时均可选加载，运行中通过 `model` 参数切换，互不干扰。增强链路引擎加载失败时降级回标准链路，不阻塞转写。

- **与 §2.3 的兼容性**：
  - 增强链路仅作用于文件转写（REQ-2.3），不进入实时转写（REQ-2.2）；
  - 串行锁保持不变：同一时刻只处理一个转写任务，无论使用哪种链路；
  - 文件保存策略（`keep` 参数）不受链路影响，两种链路均支持。

**资源预期（增强链路）：**

- 语音增强模型（DFSNet/RNNoise）约 1–10MB，内存占用小；
- 鲁棒 ASR 引擎（Whisper large-v3）约 3GB 内存，推理速度较 Zipformer 慢（纯 CPU 场景）；
- 增强链路仅按需加载，不使用时不占用内存。

---

### 2.8 预处理层 L2 增强级【新增，规划中】

<!-- wiki-meta: id=REQ-2.8 | status=planned | links=REQ-2.7 -->
<!-- 使用场景：音频信噪比低、有持续非稳态噪声（如FM广播底噪+脉冲噪声+电磁干扰），需更强的预处理。 -->
<!-- 行为边界：仅作用于文件转写；默认关，仅 enhanced/auto 高噪声时启用；依赖缺失时降级跳过。 -->

> 状态：新增需求，规划中，尚未实现。本节定义 L2 的行为与启用条件，具体算法实现与技术选型见技术设计文档。

**解决的问题：** 现有 L0（基础归一）+ L1（轻量降噪，针对稳态噪声）对非稳态、脉冲类、宽带噪声（如 FM 广播录音噪声）压制能力不足，需要在 L1 之后新增一级更强的增强处理。

**处理顺序（契约固定，REQ-2.7 增强链路的一部分）：**

```
解码 → L0 归一 → [L1 噪声自适应] → [L2 增强级] → 分块送 ASR
```

**L2 增强级包含的能力：**

| 能力 | 说明 | 启用条件 |
|:-----|:-----|:---------|
| 带通滤波 | 300Hz–3.4kHz FIR 带通滤波器，匹配 FM 窄带语音主能量带，抑制带外噪声 | 始终启用 |
| 深度学习降噪 | 使用 DFSNet / RNNoise 等轻量降噪模型，抑制稳态+非稳态噪声 | 始终启用 |
| 脉冲噪声抑制 | 中值滤波，压制 FM 信号劣化导致的噼啪声/爆音 | 始终启用 |
| 自适应启用 | 仅当 SNR 低于阈值时才进入 L2，干净音频跳过 | `auto` 模式 |

**启用方式：**

- `enhanced` 模式：强制开启 L2，跳过自适应判定；
- `auto` 模式：先做噪声分析（SNR 估计、噪声功率谱密度），判定为高噪声时启用 L2；
- 本需求不引入 L2 手动独立开关——L2 的启用由 §2.7 的 `model` 参数控制，用户无需感知 L2 的存在。

**降级与容错：**

- 深度学习降噪依赖缺失或推理失败时，降级为仅使用带通滤波 + 脉冲噪声抑制（scipy 实现），不阻断主流程；
- 所有依赖均不可用时，降级跳过 L2，回退现有 L0+L1 链路，仅打 `warning` 日志；
- 仅解码本身失败才返回 `400`（与 §2.3 一致）。

---

## 3. 对外接口契约

> 本节是系统对外的**权威契约**。内部实现（FastAPI 路由、sherpa-onnx 调用、miniaudio 解码等）见技术设计文档，不得在本节之外另立字段定义。

### 3.1 HTTP API

基础地址：`http://127.0.0.1:19531`

| 方法 | 路径 | 说明 | 状态 |
|:-----|:-----|:-----|:-----|
| GET | `/api/status` | 运行状态（running、is_processing、mic、wake_words、last_detection、history、**listen_state**） | 已实现 |
| GET | `/api/config` | 当前配置 | 已实现 |
| POST | `/api/config` | 更新配置 | 已实现 |
| GET | `/api/wakewords` | 唤醒词列表，响应体为对象 `{"wake_words":[{name, active}]}` | 已实现 |
| DELETE | `/api/wakewords/{name}` | 删除指定唤醒词 | 已实现 |
| POST | `/api/wakewords/toggle` | 启用/停用唤醒词（切换 `active` 状态） | 已实现 |
| WS | `/ws/train` | WebSocket：文本方式添加唤醒词 | 已实现 |
| POST | `/api/transcribe` | 上传录音文件返回识别结果 | 已实现 |

#### GET /api/status（已实现字段）

响应体为 JSON 对象，字段如下（与 `web/server.py::get_status` 实际返回一致）：

| 字段 | 类型 | 取值 | 说明 |
|:-----|:-----|:-----|:-----|
| `running` | 布尔 | `true`/`false` | 主监听循环是否运行中 |
| `is_processing` | 布尔 | `true`/`false` | 是否正在处理唤醒后流程 |
| `mic` | 布尔或 null | `true`/`false`/`null` | 麦克风音频流是否已建立；服务未启动时返回 `null` |
| `wake_words` | 数组 | `[{name, active}]` | 当前唤醒词列表（取自 `keywords.txt`） |
| `last_detection` | 对象或 null | `{wake_word, confidence, success, timestamp}`/`null` | 最近一次唤醒记录 |
| `history` | 数组 | `[{wake_word, confidence, success, timestamp}, ...]` | 唤醒历史（最多 200 条） |
| `listen_state` | 字符串 | `idle`/`listening` | 当前监听状态（见 §2.6） |
| `dropped_frames` | 整数 | `0` | 音频队列丢帧计数（满时丢最旧帧） |

> 注：服务未启动（`_listener is None`）时返回 `{"running": false, "mic": null, "last_detection": null, "listen_state": "idle"}`。

#### GET /api/config（已实现）

返回当前运行配置（config.yaml 合并默认值后的完整配置字典）。响应体为 JSON 对象，结构与 config.yaml 一致。

#### POST /api/config（已实现）

更新运行配置。采用 **白名单 deep-merge**——仅接受已知顶层键（`audio`/`buffer`/`sherpa`/`wake_word`/`ipc`/`logging` + UI 字段 `language`/`sensitivity`/`autosave`/`microphone`），未知键忽略并告警；已知 dict 键递归合并，绝不整体替换。

请求：JSON 对象。支持的顶层键：

| 键 | 类型 | 说明 |
|:---|:-----|:-----|
| `sensitivity` | 整数 1-10 | UI 映射：1→阈值 0.50（最低灵敏），10→阈值 0.10（最高灵敏），线性映射 |
| `microphone` | 字符串 | 麦克风设备名，服务端解析为 `audio.device`（设备索引）；无效名回退自动选择 |
| `autosave` | 布尔 | 映射为 `audio.autosave_default`，控制 `/api/transcribe` 未显式传 `keep` 时的默认落盘行为 |
| `language` | 字符串 | 预留（当前模型固定中文），透传存储 |
| `audio`/`buffer`/`sherpa`/`wake_word`/`ipc`/`logging` | 对象 | 直接 deep-merge 进当前配置，保留未提及的运行时键 |

成功响应：`{"success": true, "message": "配置已保存"}`（含灵敏度/设备变更提示）。

失败响应：`{"success": false, "error": "..."}`。

> **安全约束**：历史版本整体替换曾导致 `buffer` 等运行时键丢失、唤醒链路 KeyError 静默失效（FIX-01），现已改为 deep-merge + 白名单。

#### GET /api/wakewords（已实现字段）

响应体为 JSON 对象（非裸数组）：

```json
{
  "wake_words": [
    {"name": "你好助手", "active": true},
    {"name": "小度小度", "active": true}
  ]
}
```

| 字段 | 类型 | 说明 |
|:-----|:-----|:-----|
| `wake_words` | 数组 | 唤醒词对象数组 |
| `wake_words[].name` | 字符串 | 唤醒词显示名（取自 `keywords.txt` 中 `@` 后的文本） |
| `wake_words[].active` | 布尔 | 是否启用（当前恒为 `true`） |

#### POST /api/wakewords/toggle（已实现）

启用或停用指定唤醒词。停用后该词不再触发检测（`keywords.txt` 中移除对应行），但保留配置可随时恢复。

请求：JSON 对象。

| 字段 | 类型 | 必填 | 说明 |
|:-----|:-----|:-----|:-----|
| `name` | 字符串 | 是 | 唤醒词显示名（匹配 `wakewords_state.json` 中的 `name`） |
| `active` | 布尔 | 是 | `true`=启用，`false`=停用 |

成功响应（200）：`{"success": true, "wake_words": [{name, active}, ...]}`

失败响应：`{"success": false, "error": "未找到唤醒词「xxx」"}`

#### POST /api/transcribe（已实现）

录音文件转写接口。**同时服务两类调用方**：
1. Web 管理后台「🎙️ 录音转文字」卡片（浏览器 `<input type=file>` 上传）；
2. **其他服务（外部服务）上传录音并获取文字**——同一接口、同一套参数，通过可选表单字段控制预处理级别，便于第三方系统批量转写（如调频广播录音归档）。

请求：`multipart/form-data`。

**必填字段：**

| 字段 | 类型 | 说明 |
|:-----|:-----|:-----|
| `file` | 文件 | 录音文件，仅 `.wav` / `.mp3`（按扩展名 + `content-type` 判定） |
| `source` | 字符串（可选） | 调用方标识：`web`（默认，Web 后台）或 `service`（外部服务）。用于审计/日志区分，不影响处理逻辑 |

**可选字段（预处理控制，外部服务常用）：**

| 字段 | 类型 | 取值 | 默认 | 说明 |
|:-----|:-----|:-----|:-----|:-----|
| `preprocess` | 字符串 | `auto` / `l0` / `l0l1` / `none` | `auto` | 预处理级别：`auto`=L0 默认开+L1 噪声自适应；`l0`=仅基础归一；`l0l1`=强制开启 L1（不自适应）；`none`=跳过所有预处理直送 ASR |
| `model` | 字符串（可选） | `auto` / `enhanced` / `standard` | `auto` | 识别链路选择（见 §2.7）：`auto`=自动分析噪声水平选择链路；`enhanced`=强制增强链路（语音增强+鲁棒ASR引擎）；`standard`=强制标准链路（现有L0+L1+Zipformer） |
| `language` | 字符串（可选） | `zh` 等 | `zh` | 识别语言（预留，当前模型为中文） |
| `keep` | 字符串（可选） | `true` / `false` | `false` | 是否持久化原始录音文件：`false`=转写完即弃（默认，不落盘）；`true`=转写后将原始文件保存到 `uploads/` 目录，供后续复核/重转。仅 `service` 调用方通常需要，详见下方「文件保存策略」 |

> 说明：实时转写（REQ-2.2）**无此接口、无预处理层**，仅本文件转写接口提供 `preprocess` / `keep` 参数。

**请求约束（顺序固定：格式 → 大小 → 解码 → 预处理 → ASR）：**

| 约束 | 取值 | 违反时 |
|:-----|:-----|:-------|
| 允许格式 | 仅 `.wav` / `.mp3`（按扩展名 + `content-type` 判定） | 返回 `415` |
| 单文件大小上限 | `25 MB`（26214400 字节） | 返回 `413` |

**服务端处理顺序（内部固定）：**
`解码（miniaudio/soundfile）` → `L0 基础归一（默认开）` → `[L1 轻量降噪（auto 时噪声自适应开启）]` → `分块送 ASR`。
预处理任一级失败或依赖缺失时**降级跳过该级**并打 `warning`，不中断主流程；仅解码本身失败才返回 `400`。

**文件保存策略（默认即弃 + `keep` 显式落盘）：**

上传的原始录音文件**默认不持久化**——请求处理完成后即从临时区删除，仅返回识别文字，系统在盘上不保留任何用户录音副本（降低纯 CPU 机器磁盘占用与隐私/合规负担）。仅当调用方显式传入 `keep=true` 时，才在 ASR 完成后将原始文件保存到 `uploads/` 目录：

- 落盘路径：`uploads/<yyyy-mm-dd>/<source>_<timestamp>_<原文件名>`（`source` 为请求中的 `web` / `service`，便于审计区分）；
- 保存的是**转写前的原始文件**（未经预处理改动），保证可复跑；
- `keep=false`（默认）时不写盘，转写结束即清理临时文件；
- **保留策略**：`uploads/` 下文件默认保留 **30 天**，由后台清理任务（或启动期扫描）删除超过保留期的文件，避免无限增长；保留期固定为产品约束，不暴露给用户配置；
- `keep=true` 仅影响"是否保存原始文件"，不改变 ASR 与预处理行为；保存失败（磁盘满/无权限）仅打 `warning` 并打日志，**不阻塞转写结果返回**；
- 隐私约束：涉及他人录音（如调频广播）的原始文件落在本地 `uploads/`，仅本机 `127.0.0.1` 可达，不外传。

成功响应（200）：

```json
{
  "text": "识别出的文字内容",
  "duration": 12.3,
  "segments": [],
  "preprocess_applied": "l0+l1",
  "model_applied": "standard"
}
```

| 字段 | 类型 | 说明 |
|:-----|:-----|:-----|
| `text` | 字符串 | 识别出的完整文字 |
| `duration` | 浮点数 | 音频时长（秒） |
| `segments` | 数组 | 分段时间戳（规划版本为空，后续版本填充） |
| `preprocess_applied` | 字符串 | 实际生效的预处理级别：`none` / `l0` / `l0+l1` / `enhanced`（L2 增强级已启用）；`enhanced` 表示 L0+L1+L2 全链路生效 |
| `model_applied` | 字符串 | 实际生效的识别链路：`standard`（标准链路，L0+L1+Zipformer）/ `enhanced`（增强链路，L2+鲁棒ASR引擎）；便于调用方确认链路选择结果 |

错误响应：

| 状态码 | 含义 | 触发条件 |
|:-------|:-----|:---------|
| 400 | 读取/解码上传文件失败 | 文件损坏、格式虽合法但解码异常 |
| 413 | 文件过大（超过 25 MB） | 上传文件大小 > 25 MB |
| 415 | 不支持的音频格式（仅 MP3/WAV） | 非 MP3/WAV |
| 422 | 参数非法 | `preprocess` / `source` / `keep` / `model` 取值不在允许集合 |
| 503 | 识别引擎未就绪（模型加载失败） | `asr` 不可用 |

#### WebSocket /ws/train（已实现）

客户端发送：`{"wake_word": "你好助手"}`
服务端回复：`{"event": "complete", "message": "✅ 唤醒词「你好助手」已添加，立即生效"}`
或：`{"event": "error", "message": "..."}`

#### WebSocket /ws/asr（已实现）

实时转写推送通道。服务端在「聆听中」期间，将 ASR 的增量识别结果通过该通道推送给 Web 前端，供形态 B 呈现（见 REQ-2.2）。**本通道为后续对接 LLM 统一预留**：LLM 的流式 token 也走此通道（见下方 `llm_token` 预留位）。

桥接关系（由 `web/server.py::/ws/asr` 的 IPC 订阅回调完成）：

| IPC 广播事件 | → WS 事件 | 说明 |
|:-------------|:----------|:-----|
| `wakeword_detected` | `wakeword` | 唤醒命中，前端进入聆听态、清屏 |
| `realtime_text` | `asr_partial` | 聆听中逐字增量（前端实时显示） |
| `final_text` | `asr_result` | 一句话结束的最终文本（实时路径，沉淀历史） |
| `asr_result`（文件转写） | `asr_result` | 文件转写结果，`wake_word=null` |

**推送事件（服务端 → 客户端，均为 JSON）：**

| `event` | 含义 | 关键字段（实际实现） |
|:--------|:-----|:---------|
| `connected` | 连接就绪 | 无 |
| `wakeword` | 唤醒命中 | `wake_word`、`timestamp` |
| `asr_partial` | 流式中间结果（逐字） | `text`（累积文本）、`wake_word`（可选）、`timestamp` |
| `asr_result` | 整句最终识别（或文件转写结果） | `text`、`wake_word`（实时路径为 `null`）、`duration_seconds`（仅文件转写携带）、`timestamp` |
| `error`（预留） | 转写异常 | `message` |
| `llm_token`（预留，未实现） | 后续对接 LLM 时的流式回复 token，复用同一通道 | `session_id`、`seq`、`text`、`is_final` |

> **实现说明（与早期设计的偏差）**：当前 `asr_partial` / `asr_result` **未携带** `session_id` / `seq` / `is_final` 字段——实时路径以「IPC `realtime_text` → WS `asr_partial`，IPC `final_text` → WS `asr_result`」整句粒度桥接，前端以「唤醒 `wakeword` 清空、最终 `asr_result` 沉淀」区分句边界，暂不做句内 `seq` 去重。`session_id` / `seq` / `is_final` 为后续对接 LLM 或支持多轮并发时再补的扩展位（届时 IPC 侧同步改为 `asr_partial`/`asr_result` 语义，见 §3.2 备注）。

**示例流（一句「你好助手」→「今天天气真好」）：**

```json
{"event":"connected"}
{"event":"wakeword","wake_word":"你好助手","timestamp":1718612345.678}
{"event":"asr_partial","text":"今天","wake_word":"你好助手","timestamp":1718612346.1}
{"event":"asr_partial","text":"今天天气真好","wake_word":"你好助手","timestamp":1718612347.2}
{"event":"asr_result","text":"今天天气真好","wake_word":null,"timestamp":1718612347.5}
```

---

### 3.2 IPC 事件

消息格式：JSON 文本行（每行一条，以 `\n` 分隔），单向广播（服务端 → 客户端），绑定 `127.0.0.1`，仅本地不暴露网络。

| 事件名 | 触发时机 | 字段 | 状态 |
|:-------|:---------|:-----|:-----|
| `wakeword_detected` | 唤醒词命中 | `wake_word`（字符串）、`timestamp`（浮点时间戳） | 已实现 |
| `state_changed` | 监听状态变化（由 main.py `_set_listen_state` 驱动） | `state`（`idle`/`listening`）、`wake_word`（字符串，进入聆听中时携带唤醒词，否则 `null`）、`timestamp`（浮点时间戳） | 已实现 |
| `realtime_text` | 流式中间结果（逐字，聆听中持续） | `text`（字符串，累积文本）、`wake_word`（可选，唤醒起始条携带）、`timestamp`（浮点时间戳） | 已实现 |
| `final_text` | 一句话结束的最终文本（静音回落 idle 时由 `_finalize_listening` 广播） | `text`（字符串）、`timestamp`（浮点时间戳） | 已实现 |
| `asr_result` | 文件转写完成（由 `POST /api/transcribe` 广播） | `wake_word`（`null`，文件转写无唤醒词）、`text`（字符串）、`duration_seconds`（浮点数）、`timestamp`（浮点时间戳） | 已实现 |
| `llm_token`（预留，未实现） | 后续对接 LLM 的流式回复 | `session_id`、`seq`、`text`、`is_final` | 预留 |

示例：

```json
{"event": "wakeword_detected", "wake_word": "你好助手", "timestamp": 1718612345.678}
{"event": "state_changed", "state": "listening", "wake_word": "你好助手", "timestamp": 1718612345.678}
{"event": "realtime_text", "text": "今天天气真好", "wake_word": "你好助手", "timestamp": 1718612347.2}
{"event": "final_text", "text": "今天天气真好", "timestamp": 1718612347.5}
{"event": "state_changed", "state": "idle", "wake_word": null, "timestamp": 1718612348.012}
{"event": "asr_result", "wake_word": null, "text": "今天天气真好", "duration_seconds": 4.5, "timestamp": 1718612400.0}
```

> **实现说明**：实时转写路径的 IPC 事件命名为 `realtime_text`（增量）与 `final_text`（整句终结），由 `web/server.py::/ws/asr` 桥接为 WebSocket 的 `asr_partial` / `asr_result`（见 §3.1）。文件转写结果走 IPC `asr_result`（与 §3.1 同义）。`session_id`/`seq`/`is_final` 为后续扩展位（届时 IPC 实时事件将升级为 `asr_partial`/`asr_result` 语义并携带 `session_id`/`seq`）。`llm_token` 为后续对接 LLM 预留，复用同一 IPC/WebSocket 字段结构。

---

## 4. 资源与非功能约束

- 内存占用：识别模型 ~160MB + 唤醒模型 ~5MB + 运行时（原「≤ 100MB」约束基于 14M 小模型设定，2026-08 换用 zipformer-large 后已超出，需重新评审）；
- CPU 占用 ≤ 20%（单核）；
- 稳定运行：无崩溃连续 30 天；
- 日志自动轮转，保留上限 100MB / 30 天；
- 麦克风断开后自动重连（最长间隔 30 秒）；
- 识别模型加载失败时，唤醒检测功能不受影响（7×24 主链路优先）；
- 唤醒检测误触发率目标：< 0.5 次/小时（中文专用 KWS 模型，方案选型见 [唤醒词专题](../对外讲解/04-唤醒词专题.md)）。

---

## 5. 范围

**本次及后续范围：**

- 自定义中文唤醒词（文本配置）；
- 录音文件 Web 上传转文字；
- 唤醒后实时语音转文字；
- Qwen3-ASR 双引擎演进（见 `设计方案/ASR引擎-Qwen3-ASR实施方案.md`）；
- **高噪声 FM 广播录音增强转写（§2.7，新增，规划中）**：带通滤波 + 深度学习降噪 + 脉冲噪声抑制 + 鲁棒 ASR 引擎；
- **预处理层 L2 增强级（§2.8，新增，规划中）**：在现有 L0/L1 之后新增 L2，为增强链路提供语音增强前端。

**不在范围（已决策移除）：**

- 不保留下游 HTTP 转发（本项目自做 ASR）；
- 不保留 Silero VAD（改用 sherpa-onnx 内置 Endpoint 检测）；
- 不保留录音训练 / 自动校准流程（KWS 改为文本配置唤醒词）；
- 不引入 ffmpeg 命令行（用纯 Python 的 `miniaudio` 解码 MP3/WAV）。

---

## 6. 实现进度对照

| 功能 | 需求条款 | 代码状态 |
|:-----|:---------|:---------|
| 中文唤醒词检测（sherpa-onnx） | §2.1 | ✅ 已实现 |
| 文本增删唤醒词（Web/WebSocket） | §2.4、§3.1 | ✅ 已实现 |
| 唤醒事件 IPC 广播 | §2.5、§3.2 | ✅ 已实现 |
| 录音文件转文字（Web 上传） | §2.3、§3.1 | ✅ 已实现（`asr/engine.py` + `POST /api/transcribe`） |
| 唤醒后实时转文字 | §2.2、§3.1、§3.2 | ✅ 已实现（main.py 三状态/`_finalize_listening` + WS /ws/asr 桥接） |
| 监听状态指示（聆听中三态） | §2.6、§3.1、§3.2 | ✅ 已实现（`_listen_state` + `state_changed` + `listen_state`） |
| 配置精简（阈值/分数固化为代码常量） | 技术设计 §5 | ✅ 已实现（config.yaml 仅 5 行，threshold/score 已移除） |
| 高噪声 FM 广播录音增强转写 | §2.7、§3.1 | 🚧 规划中（新增需求，尚未实现） |
| 预处理层 L2 增强级 | §2.8 | 🚧 规划中（新增需求，尚未实现） |

---

## 7. 验收标准（AC，Wiki 条目化）

> 本节将需求拆解为可验收的标准（AC-x.x.x），每条带 `status` 与反向 `links`。
> 详细测试用例见 `../测试验证/speechflow-验收测试用例.md`。

### AC-2.1.1 唤醒词检测与运行时增删【已实现】
<!-- wiki-meta: id=AC-2.1.1 | status=implemented | source=wakeword/detector.py | links=REQ-2.1,TC-2.1.1,TC-2.1.2 -->

- 给定含唤醒词的测试音频，`WakeWordDetector.process(frame)` 能返回命中 `(唤醒词文本, None)`；
- `add_keyword_chinese("你好新词")` 能将拼音行追加到 `keywords.txt` 并热加载生效；
- `remove_keyword_chinese("你好新词")` 能从 `keywords.txt` 移除并热加载；
- 同名重复添加返回 `False`（幂等）。

### AC-2.1.2 唤醒词 Web/WebSocket 管理【已实现】
<!-- wiki-meta: id=AC-2.1.2 | status=implemented | source=web/server.py | links=REQ-2.1,REQ-2.4,TC-2.1.3 -->

- `GET /api/wakewords` 返回 `{"wake_words":[{name, active}]}` 结构（对象包裹数组）；
- `WebSocket /ws/train` 收到 `{"wake_word":"..."}` 后回复 `{"event":"complete","message":"..."}`。

### AC-2.2.1 实时转写流程【已实现】
<!-- wiki-meta: id=AC-2.2.1 | status=implemented | source=main.py(_on_wakeword_detected/_main_loop/_finalize_listening),web/server.py(/ws/asr) | links=REQ-2.2,REQ-2.4,REQ-2.6,TC-2.2.1 -->

- 唤醒后进入 listening，缓冲音频+后续音频送 ASR；
- **流式逐字**：ASR 增量结果通过 `WS /ws/asr` 推送 `asr_partial`（`is_final=false`），直至本句结束推送终结条（`is_final=true`）；
- 静音结束输出最终文字，通过 IPC 广播 `asr_result`，同时 `WS /ws/asr` 推送对应 `asr_result`；
- **Web 呈现（形态 B）**：聆听中期间状态灯旁实时显示 `asr_partial` 逐字结果，本句结束后文字沉淀到「💬 实时转写」历史卡片；前端仅消费 `/ws/asr`，不轮询 `/api/status`；
- 推送通道预留 LLM 扩展位（`session_id`/`seq`/`llm_token`），后续对接 LLM 复用同一通道；
- 本验收点仅覆盖 REQ-2.2 实时转写呈现，不涉及 REQ-2.3 文件上传转写。

### AC-2.3.1 录音文件转写【已实现】
<!-- wiki-meta: id=AC-2.3.1 | status=implemented | source=web/server.py(POST /api/transcribe),asr/engine.py | links=REQ-2.3,TC-2.3.1 -->

- `POST /api/transcribe` 接收 MP3/WAV，返回 `{text, duration, segments, preprocess_applied}`；
- 非 MP3/WAV 格式（按扩展名 / `content-type` 判定）返回 `415`，且不尝试解码；
- 单文件超过 25 MB（26214400 字节）返回 `413`，且不读取文件内容；
- 校验顺序为「格式 → 大小 → 解码」，即格式与大小校验发生在读取/解码之前；
- **音频预处理层（仅本需求，不进实时流）**：默认 `auto`=`L0 基础归一（声道/重采样/音量归一/静音裁剪）` + `L1 轻量降噪（噪声自适应开启）`；处理顺序固定为「解码 → L0 → [L1] → 分块 ASR」；
- 预处理任一级失败或依赖缺失时**降级跳过**并打 `warning`，不中断；仅解码失败返回 `400`；
- **外部服务接口**：支持 `source=service` 与 `preprocess` 参数（`auto`/`l0`/`l0l1`/`none`），非法取值返回 `422`；响应含 `preprocess_applied` 字段回显实际生效级别；
- **文件保存策略（默认即弃）**：转写完成后原始录音**默认不落盘**（用完即弃），系统不保留用户录音副本；仅当显式传 `keep=true` 时保存原始文件至 `uploads/<yyyy-mm-dd>/<source>_<timestamp>_<原文件名>`，保留期固定 30 天、到期清理；`keep` 取值非 `true`/`false` 时返回 `422`；保存失败（磁盘满/无权限）仅打 `warning`，不阻塞转写结果返回。

### AC-2.4.1 运行状态查询契约【已实现】
<!-- wiki-meta: id=AC-2.4.1 | status=implemented | source=web/server.py::/api/status | links=REQ-2.4,TC-2.4.1 -->

- `GET /api/status` 返回 `running`、`is_processing`、`mic`、`wake_words`、`last_detection`、`history` 六个字段；
- 服务未启动（`_listener is None`）时返回 `{"running": false, "mic": null, "last_detection": null}`。

### AC-2.5.1 IPC 唤醒事件广播【已实现】
<!-- wiki-meta: id=AC-2.5.1 | status=implemented | source=utils/ipc.py::broadcast | links=REQ-2.5,TC-2.5.1 -->

- `IPCServer.broadcast({"event":"wakeword_detected",...})` 将 JSON 行推送给所有已连接客户端；
- 客户端断开后自动从广播列表清理，不影响其他客户端。

### AC-2.6.1 监听状态指示【已实现】
<!-- wiki-meta: id=AC-2.6.1 | status=implemented | source=main.py(_listen_state/_set_listen_state),web/server.py(/api/status listen_state) | links=REQ-2.6,TC-2.6.1 -->

- `/api/status` 含 `listen_state` 字段（`idle`/`listening`）；状态变化广播 `state_changed` 事件。

### AC-2.7.1 高噪声 FM 广播录音增强转写链路【规划中】
<!-- wiki-meta: id=AC-2.7.1 | status=planned | links=REQ-2.7 -->

- `POST /api/transcribe` 接受 `model` 参数（`auto`/`enhanced`/`standard`），非法取值返回 `422`；
- `model=standard` 时行为与现有 §2.3 一致（L0+L1+Zipformer），`preprocess_applied` 返回 `l0` 或 `l0+l1`，`model_applied` 返回 `standard`；
- `model=enhanced` 时启用增强链路：L2 增强级（带通滤波+降噪+脉冲抑制）+ 鲁棒 ASR 引擎，`preprocess_applied` 返回 `enhanced`，`model_applied` 返回 `enhanced`；
- `model=auto` 时系统自动分析噪声水平选择链路，响应中回显实际生效值；
- 响应体含 `model_applied` 字段（`standard`/`enhanced`），回显实际生效的识别链路；
- 增强链路依赖缺失时（如降噪模型未加载、鲁棒 ASR 引擎不可用）降级回标准链路，不阻塞主流程，仅打 `warning` 日志。

### AC-2.7.2 增强链路结果可观测【规划中】
<!-- wiki-meta: id=AC-2.7.2 | status=planned | links=REQ-2.7 -->

- 同一份高噪声录音文件，使用 `model=standard` 和 `model=enhanced` 分别转写，增强链路应产出明显更优的识别效果（文字准确率显著高于标准链路）；
- 增强链路的转写延迟可高于标准链路（因含语音增强+鲁棒 ASR 推理），但不应出现超时崩溃；
- 前端上传页面提供 `model` 参数下拉选项（`auto`/`enhanced`/`standard`），用户可切换后重新转写，对比效果。

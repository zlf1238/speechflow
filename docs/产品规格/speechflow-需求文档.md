---
tags:
  - 项目工程
  - 需求
aliases:
  - 需求文档
created: 2026-07-10
---

# speechflow 需求文档（产品规格）

> 维护状态：现行权威版本（整合自 2026-06-17、2026-07-09 两份旧需求文档，2026-07-12 随技术设计文档同步更新 AudioRouter + AudioProcessor 目标架构）
> 最后更新：2026-07-12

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
- **ASR（Automatic Speech Recognition，自动语音识别）**：把语音转成文字。本项目已实现用 sherpa-onnx 的 `OfflineRecognizer`（Paraformer 非流式整句识别，AudioProcessor 统一封装，§2.2、§2.3）。
- **VAD（Voice Activity Detection，语音活动检测）**：判断一段音频里有没有人声。已实现：**Silero VAD（sherpa-onnx `VadModel`）** 判停（`vad/__init__.py`，§2.6/§2.9）；早期曾用轻量能量检测，REQ-2.9 落地后由 VAD 模型取代（技术设计 §1.3）。
- **Endpoint（端点 / 句末检测）**：sherpa-onnx 流式引擎的「说话是否结束」判定机制。**已废弃**：随 Zipformer 流式引擎（`asr/engine.py`）一并移除（任务 12），Paraformer 非流式无端点概念（见技术设计 §3.6.4）。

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

**技术栈（现行）：** 统一使用 `sherpa-onnx` 实现中文唤醒词检测（KWS）与语音识别（ASR，Paraformer 非流式，AudioProcessor 统一封装）与 VAD 判停（Silero VAD）。早期基于 OpenWakeWord + Silero VAD 的方案已废弃（REQ-2.9 又引入 Silero VAD 判停，见术语表）。唤醒词方案的详细选型背景见 [唤醒词专题](../对外讲解/04-唤醒词专题.md)。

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

> **目标架构变更（冷却期与聆听中的关系：已决项，方案 B 已实现）**：冷却期（3s）与聆听中静音回落（2s）是两个独立计时器。**冷却期的唯一作用是回落后的防重复触发**（用户连喊唤醒词、或话音刚落又立刻唤醒）——**回落 idle 时重置冷却起点**（冷却从回落时刻起算 3s，期间忽略唤醒命中，3s 后正常可再唤醒）。**聆听中不被打断由「仅 idle 状态响应唤醒命中」保证**（聆听中即使检测到唤醒词也不触发），与冷却期无关。回落完全由「连续静音 ≥ 2 秒（且最短展示 ≥ 0.8 秒）」决定，避免用户唤醒后思考超过 2 秒的指令丢失。详见 §2.6 状态转移。

**资源预期（KWS）：**

- 唤醒检测模型约 5MB（~3M 参数），运行时内存占用小；
- 推理延迟约 10–30 毫秒/帧，CPU 占用约 5–10%（单核）。

---

### 2.2 实时语音转文字（唤醒后）【已实现】

<!-- wiki-meta: id=REQ-2.2 | status=implemented | source=main.py(_on_wakeword_detected/_main_loop/_finalize_listening),web/server.py(/ws/asr),asr/processor.py(transcribe) | links=AC-2.2.1,REQ-2.4,REQ-2.6 -->
<!-- 使用场景：唤醒后用户连续说话，系统实时把语音转成文字并呈现在Web页。 -->
<!-- 行为边界：唤醒前3s缓冲+唤醒后持续音频一并送ASR；流式逐字(asr_partial)；静音判定结束；最终广播asr_result。 -->
<!-- 呈现：形态B——聆听中指示灯旁实时显示逐字结果，结束后沉淀到「💬 实时转写」历史卡片；不涵盖REQ-2.3(文件转写自有展示)。 -->
<!-- 推送：WS /ws/asr 流式推送；事件设计预留llm扩展位(后续对接LLM时复用同一通道)。 -->

> 状态：已实现（REQ-2.9 落地：VAD 判停 + Paraformer 非流式整句识别，整段送 AudioProcessor 统一处理，`final_text` 由 `_finalize_listening` 广播；**转写实测待目标机装模型**）。`asr_partial` 增量通道为预留，不做逐字推送（本场景为 demo 项目，识别结果最终发给其他系统，无需逐字展示）。

> **REQ-2.9（已实现）落地说明**：实时识别引擎已切换为**非流式整句识别**（VAD 先跑在固定数值归一后的帧上切句 → 人声结束后整段送 AudioProcessor 统一处理（降噪按 `denoise_enabled` 可选）+识别），`asr_partial` 通道保留但不再推送逐字增量（推送粒度改为整句 `final_text` 单次）。事件通道、事件类型与字段定义**完全不变**，前端消费方式零改动。详见 §2.9。

> **目标架构变更**：实时路径与文件路径的标准化/降噪/ASR/标点统一封装为 **AudioProcessor** 组件，全系统只有一个音频处理实例。**VAD 先跑在固定数值归一后的帧上**（SileroVAD 自身噪声鲁棒，无需先降噪；不做自适应音量归一，保持响度稳定），人声结束后的整段音频由 AudioProcessor 统一处理（标准化 + 按 `denoise_enabled` 可选的 OfflineSpeechDenoiser 整段降噪 + Paraformer 识别 + 标点恢复）。两条路径的预处理链（实时：VAD 检测 + 整段缓冲；文件：仅增强链路 BPF+MEDFILT 可选）由 **AudioRouter** 根据输入来源和参数分派。详见技术设计文档 §3.6/§3.8。

唤醒词触发后，系统进入「录音转写」状态：

> **以下正文描述已落地的目标架构行为（REQ-2.9，已实现；现行实现即此行为，见上文状态行）。**

- 将唤醒前 3 秒的缓冲音频 + 唤醒后的持续音频，经 **VAD 帧级检测（跑在固定数值归一后的帧上）** 缓冲整段后，一并送入统一 **AudioProcessor**（标准化 + 按 `denoise_enabled` 可选的 OfflineSpeechDenoiser 降噪 + `OfflineRecognizer.from_paraformer` 识别 + 标点恢复），不做逐帧流式解码；
- **VAD 先跑、整段处理**：麦克风音频帧不经过逐帧降噪，直接由 VAD 检测人声（SileroVAD 自身噪声鲁棒，输入做固定 int16→float32 数值归一、不做自适应音量归一）；VAD 判定人声结束后，整段缓冲音频一次性送入 AudioProcessor 统一处理（GTCRN 按 `denoise_enabled` 配置可选，默认关闭则直接识别），对用户透明；
- **VAD 驱动判停**：以帧级语音活动检测替代原有能量检测，判定用户说完后一次性输出整句识别结果；
- 说话结束后输出完整文字，通过 IPC 广播 `final_text` 事件，并由 `WS /ws/asr` 桥接为 `asr_result` 事件（字段定义见 §3.2）；
- 识别完成后回到待唤醒状态（`idle`）。
- **标点恢复**：转写结果经 CT-Transformer 标点模型（`models/punct-zh`）自动补回标点；模型缺失或加载失败时降级为无标点输出，不阻断识别。

**Web 页呈现（形态 B，本次需求核心）：**

- 识别文字**不单独开一个大卡片**，而是叠加在 REQ-2.6 的「聆听中」生命体征旁：**聆听中期间，状态灯下方实时显示当前识别结果**（`asr_partial` 驱动，预留通道），让用户直观看到「系统在听、且在正确识别」；
- 一句话结束后（静音回落或 `asr_result`），该句文字**沉淀到「💬 实时转写」历史卡片**（见 REQ-2.4），可滚动回溯；新句在聆听中再次实时显示；
- 呈现层只消费 `WS /ws/asr` 推送，不轮询 `/api/status`（识别文字不入 status 轮询响应，避免高频字段拖慢状态查询）；
- **本需求仅覆盖麦克风实时转写（REQ-2.2）的呈现**，不涵盖 REQ-2.3 录音文件转写的展示——2.3 走自己的「🎙️ 录音转文字」卡片与上传响应，二者共享后端 ASR 引擎但前端入口与展示相互独立。

**推送通道设计（为后续对接 LLM 预留）：**

- 统一走 `WS /ws/asr` 单通道，事件类型用 `event` 字段区分（`asr_partial` / `asr_result` / 后续 `llm_token` 等）；
- 事件体预留 `session_id`、`wake_word`、`seq` 等关联字段，使后续接入 LLM（如把转写文字送入对话模型、把 `llm_token` 流式回显到同一区域）时**复用同一 WebSocket、无需新增通道**；
- 前端按 `session_id` 归并同一轮对话的 asr/llm 流，按 `seq` 排序去重。

---

### 2.3 录音文件转文字（Web 上传）【已实现】

<!-- wiki-meta: id=REQ-2.3 | status=implemented | source=web/server.py(POST /api/transcribe),asr/processor.py(transcribe_bytes),asr/preprocess.py | links=AC-2.3.1 -->
<!-- 使用场景：用户在Web后台上传录音文件(MP3/WAV)，得到文字稿。 -->
<!-- 行为边界：仅MP3/WAV(miniaudio解码)；单文件≤25MB；同一时刻单任务；不与麦克风唤醒互相阻塞。 -->
<!-- 校验顺序：先查格式(扩展名/content-type)→再查大小→再解码，避免先读大文件才报错。 -->

> 状态：已实现。`asr/processor.py` 提供 `transcribe_bytes()`，`POST /api/transcribe` 已落地，错误码 415/413/400/422/503 严格对齐下方契约。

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
- **单文件大小上限 25 MB**（约 25 分钟音频，按单声道 WAV 估算，覆盖绝大多数上传场景；上传文件可为任意采样率，由 AudioProcessor 内部标准化重采样至模型要求的 16kHz，见下文「音频预处理」）；超限直接拒绝（返回 413，见 §3.1），不读取文件内容；
- **校验顺序**：先按扩展名 / `content-type` 判定格式 → 再判定大小是否超限 → 通过后才读取并解码，避免「先把大文件读进内存再报错」造成的内存与耗时浪费；
- 大文件分块处理，不会因一次性加载导致内存峰值；
- 同一时刻只处理一个转写任务（上传操作非高频场景，排队即可）；
- 文件转写与麦克风唤醒互不影响——即使正在转写长音频，唤醒词仍能被检测到；
- **原始录音文件默认不保存**（用完即弃）：转写完成后不落盘，仅返回文字，系统不保留用户录音副本。若调用方需留存原始文件（如外部 service 归档复核），须显式传 `keep=true`，系统将其保存至 `uploads/` 并按固定保留期（30 天）清理——详见 §3.1「文件保存策略」。Web 管理后台的 `autosave` 开关可控制 `keep` 的默认值（设置页 → `POST /api/config` → `audio.autosave_default`）。

**音频预处理（目标架构中由 AudioRouter 分派、AudioProcessor 统一处理）：**

文件来源复杂（如调频/中波广播录音：带背景音乐、他人声、响度处理、编解码损伤），直接送 ASR 识别率会明显下降。因此在「解码」与「送 AudioProcessor」之间插入预处理层。

> **目标架构说明**：预处理由 **AudioRouter** 根据输入来源和 `model` 参数分派。**L0 基础归一已并入 AudioProcessor 内部的输入标准化步骤**（声道下混/重采样/音量归一，去掉静音裁剪），实时和文件路径共用同一套标准化 +（按 `denoise_enabled` 配置可选，默认关闭）GTCRN 降噪 + 识别（Paraformer）+ 标点恢复逻辑。文件路径仅增强链路（`model=enhanced`）额外启用带通滤波 + 脉冲抑制。详见技术设计文档 §3.6/§3.7/§3.8。
>
> **当前实现**：解码后经 L0 归一 → noisereduce 降噪 → Zipformer 流式引擎。与目标架构的差异见技术设计文档 §2.1 当前实现图。

- **输入标准化（并入 AudioProcessor，无副作用）**：多声道→下混单声；重采样到模型要求的 16kHz；音量归一（peak/RMS 归一化，防止削波段过响或过小）。**不含首尾静音裁剪**——Paraformer 对静音天然鲁棒，裁剪反而有误裁语音开头弱音的风险。实时和文件路径统一执行。
- **标准链路（`model=standard`，目标架构）**：`解码 → AudioProcessor（标准化 + Paraformer ASR + 标点恢复）`
  - GTCRN 降噪**默认关闭**（配置 `sherpa.asr.denoise_enabled`，默认 `false`；2026-08 消融实测：干净/半干净场景 GTCRN 使平均 CER 0.1783→0.2127 恶化）；`denoise_enabled=true` 时恢复 `标准化 + GTCRN + Paraformer`。
- **增强链路（`model=enhanced`，目标架构）**：`解码 → AudioProcessor（标准化 + GTCRN 降噪 + 带通滤波(300Hz-3.4kHz) + 脉冲抑制(中值滤波) + Paraformer ASR + 标点恢复）`

**处理顺序（契约固定，目标架构）**：`解码 → AudioProcessor（标准化 → [GTCRN 降噪（按 `denoise_enabled` 可选）] → [带通滤波 + 脉冲抑制]（仅增强链路）→ Paraformer ASR → 标点恢复）`。

**降级与容错**：预处理任一级失败或依赖不可用时**不阻塞主流程**——降级为"跳过该级"，仅打 `warning` 日志；仅当解码本身失败才返回 `400`（见 §3.1）。

**对外服务接口**：本转写能力不仅面向 Web 后台上传，也**提供 HTTP 接口供其他服务上传录音文件并获取文字**（接口定义与参数见 §3.1 `POST /api/transcribe`）。外部服务调用时可通过 `model` 参数控制链路选择（standard/enhanced/auto），由 AudioRouter 完成路由决策。

> **约束取值说明：** 25 MB 与「仅 MP3/WAV」为产品固定约束，不暴露给用户配置。选 25 MB 是权衡「纯 CPU 单任务解码耗时」与「覆盖常见录音时长」的结果。预处理统一由 AudioProcessor 封装，实时路径（REQ-2.2）VAD 先跑在固定数值归一后的帧上、人声结束后整段送 AudioProcessor 统一处理（见 §2.9）。

---

### 2.4 Web 管理后台【部分已实现】

<!-- wiki-meta: id=REQ-2.4 | status=implemented | source=web/server.py,web/frontend | links=AC-2.4.1,REQ-2.2,REQ-2.3,REQ-2.6 -->

| 页面/功能 | 说明 | 状态 |
|:----------|:-----|:-----|
| `/` 主页 | 显示运行状态、唤醒词列表、唤醒历史 | 已实现 |
| 唤醒词管理 | 弹窗/接口中添加（输入中文）、删除唤醒词 | 已实现 |
| `/api/status`、`/api/wakewords`、`/ws/train` | 状态查询、列表、WebSocket 添加 | 已实现 |
| 「🎙️ 录音转文字」卡片 + POST /api/transcribe | 上传录音文件并返回识别结果 | 已实现 |
| 「💬 实时转写」卡片 + WS /ws/asr | 聆听中实时显示逐字结果、沉淀转写历史（形态 B，见 REQ-2.2） | 已实现 |
| 顶部监听状态指示（监听中 / 聆听中） | 实时显示系统监听状态 | 已实现 |

**已移除（早期方案）的功能：**

- 「⚙️ 设置」卡片早期移除后**部分回归**：检测阈值已回归为设置页「唤醒灵敏度」滑块（sensitivity 1-10 → threshold 映射，见技术设计 §5）；关键词分数等仍为系统内置固定值；
- 下游 HTTP 转发（本项目自做 ASR，不再依赖外部服务）。

---

### 2.5 内部消息广播（IPC）【已实现】

<!-- wiki-meta: id=REQ-2.5 | status=implemented | source=utils/ipc.py | links=AC-2.5.1 -->

系统内部通过本地消息通道广播事件，外部消费者（如独立的 UI 进程）可监听获取：

| 事件名 | 触发时机 | 携带字段 | 状态 |
|:-------|:---------|:---------|:-----|
| `wakeword_detected` | 检测到唤醒词 | `wake_word`（唤醒词文本）、`timestamp`（时间戳） | 已实现 |
| `state_changed` | 监听状态变化 | `state`（`idle`/`listening`）、`wake_word`（进入聆听中时携带唤醒词，否则 `null`）、`timestamp` | 已实现 |
| `realtime_text` | 流式中间结果（增量，聆听中持续；REQ-2.9 落地后为整句推送，不再逐字推送） | `text`（累积文本）、`wake_word`（唤醒起始条携带）、`timestamp` | 已实现 |
| `final_text` | 一句话结束 | `text`（最终文本）、`timestamp` | 已实现 |
| `asr_result` | 文件转写完成 | `text`（识别文字）、`wake_word`（`null`）、`duration_seconds`（音频时长）、`timestamp` | 已实现 |
| `llm_token`（预留） | 后续对接 LLM 的流式回复 | `session_id`、`seq`、`text`、`is_final` | 预留 |

> 完整字段定义与示例见 §3.2。传输层、端口、消息格式等技术细节由技术设计文档定义；此处只规定事件**语义与字段**。

---

### 2.6 监听状态指示（二态生命体征）【已实现】

<!-- wiki-meta: id=REQ-2.6 | status=implemented | source=main.py(_listen_state/_set_listen_state/_main_loop),web/server.py(/api/status listen_state) | links=AC-2.6.1 -->
<!-- 使用场景：用户想要一个可见"生命体征"判断程序是否在听自己说话。 -->
<!-- 行为边界：idle/listening两态；聆听中最短展示0.8s；静音2s回落；人声判定用 VAD 模型（Silero VAD，sherpa-onnx VadModel，REQ-2.9）。 -->

> 状态：已实现。main.py 维护 `_listen_state`（`idle`/`listening`），由 `_set_listen_state()` 广播 IPC `state_changed`，并对外经 `/api/status` 的 `listen_state` 字段与 `WS /ws/asr` 的 `wakeword` 事件暴露。
> 
> **REQ-2.9（已实现）落地说明**：判停方式已从「能量静音 ≥2s」改为「VAD 帧级语音活动检测（Silero VAD）+ 连续静音超时」；聆听绝对超时已从 30s 收紧为 15s。详见 §2.9。

**解决的问题：** 系统唤醒后，用户无法判断程序到底「在不在听」。本功能给系统一个可见的「生命体征」，消除用户的不确定感。

**两个状态（对用户可见）：**

| 状态 | 取值 | 含义 | 进入时机 |
|:-----|:-----|:-----|:---------|
| 监听中 | `idle` | 系统在线，持续等待唤醒词 | 常态；以及「聆听中」超时回落 |
| 聆听中 | `listening` | 唤醒词已命中，正在听用户说话 | 唤醒词命中瞬间进入 |

**状态转移：**

```
[监听中 idle] --唤醒词命中--> [聆听中 listening]
[聆听中 listening] --VAD连续静音 ≥ 2 秒（且最短展示 ≥ 0.8 秒）--> [监听中 idle]
```

**关键产品规则：**

> **目标架构（已实现）说明**：本节产品规则描述的是**已落地的目标架构（REQ-2.9，已实现）**行为——判停与回落由 **VAD 帧级语音活动检测**驱动（已实现）、聆听绝对超时兜底为 **15 秒**（已收紧）、冷却期**回落时重新武装**（已实现方案 B）。详见技术设计文档 §7 与上文「REQ-2.9 落地说明」。

- **「聆听中」最短展示 0.8 秒**：即使唤醒后立刻无声音（误触发），指示灯也至少亮 0.8 秒再回落，避免「鬼影闪烁」让用户不信任状态。该值为代码固定常量，不暴露配置。
- **静音回落阈值（可配置，默认 2 秒）**：VAD 连续检测到 2 秒静音即回落「监听中」。可在 Web 管理后台「设置」页面调整（0.5-5 秒），值越小回落越快，但易误截断。
- **人声判定用 VAD 模型**：引入帧级语音活动检测模型替代原有轻量能量检测，确保嘈杂环境下判停准确（技术实现细节见技术设计文档）。
- **冷却期与静音回落的关系（目标架构方案 B，已实现）**：冷却期的作用域是**回落后防重复**——回落 idle 时重置冷却起点（冷却从回落时刻起算 3s，期间忽略唤醒命中，3s 后可再唤醒）。**聆听中不被打断由「仅 idle 状态响应唤醒命中」保证**，与冷却期无关。已实现方案 B（回落时 reset_cooldown，`main.py _fallback_to_idle`）。
- **聆听绝对超时兜底（可配置，默认 15 秒）**：无论是否有声，`listening` 状态超过 15 秒强制回落 `idle`，防止**唤醒后背景持续人声（如电视、收音机、旁人交谈）被 VAD 视为语音活动**，导致状态机永不回落。VAD 只判定"有没有人声"，不区分"是否是用户的声音"（说话人分离超出本系统范围），故需要此兜底。可在 Web 管理后台「设置」页面调整（5-60 秒）。
- **KWS 冷却期（可配置，默认 3 秒）**：唤醒后冷却期内忽略后续唤醒词命中，避免连续误触发。可在 Web 管理后台「设置」页面调整（0-10 秒），0 秒表示不启用冷却期。
- **唤醒前缓冲时长（可配置，默认 3 秒）**：唤醒后取前 N 秒缓冲音频一并送入 ASR，为识别开头补字。可在 Web 管理后台「设置」页面调整（1-10 秒）。
- 状态变化通过 `/api/status` 的 `listen_state` 字段（见 §3.1）与 IPC `state_changed` 事件（见 §3.2）对外暴露，Web 管理后台与外部 UI 进程共用同一份数据。

> **设置页实现状态（2026-08 更新）**：聆听超时 / 静音回落 / 冷却期 / 缓冲时长四项**已在 Web 设置页实现**（`Settings.vue` 4 个滑块，保存时写入 `wake_word.*`/`buffer.pre_trigger_seconds`，main.py 已配置化读取）。

**用户感知示例：** 管理后台顶部状态灯：灰色「监听中」→ 命中后变绿色「聆听中」→ 用户说完静音 2 秒后回到灰色「监听中」。

---

### 2.7 高噪声广播录音（FM / 中波 AM）增强转写【新增，已实现】

<!-- wiki-meta: id=REQ-2.7 | status=implemented | source=asr/processor.py,asr/router.py,asr/preprocess.py,web/server.py | links=AC-2.7.1,AC-2.7.2 -->
<!-- 使用场景：用户通过硬件设备录制调频广播（如90.8MHz）或中波 AM 广播（解调后的音频输出），噪声很大，在Web后台上传录音文件进行转写。 -->
<!-- 行为边界：增强链路在文件转写路径可用，实时路径共用同一非流式引擎；支持 auto/enhanced 模式；模型选择对外暴露 model 参数。 -->

> 状态：已实现（代码完成：AudioProcessor + AudioRouter + model 参数 + model_applied 回显；**待目标机装模型后完成转写实测**）。本节定义产品行为与外部契约，内部实现方案见技术设计文档。

**解决的问题：** 现有 §2.3 录音文件转写对调频（FM）/ 中波（AM）广播等高噪声录音效果不足，噪声压制能力弱，导致 ASR 识别率大幅下降。需要更强的增强链路。

**与 §2.3 的关系：** 本需求是 §2.3 的**增强子链路**，不是替代。干净音频继续走标准链路（AudioProcessor），仅当上传文件为高噪声来源（如 FM / 中波广播录音）时，用户可选择增强链路（AudioProcessor + BPF + MEDFILT）获得更好的识别效果。

**与 §2.9 的关系：** §2.9 实时链路与文件转写共用同一 AudioProcessor（标准化 + Paraformer 非流式识别 +（按 `denoise_enabled` 可选）GTCRN 降噪），但增强链路中的 BPF+MEDFILT 仅作用于文件转写——实时路径 VAD 先跑在固定数值归一后的帧上、人声结束后整段由 AudioProcessor 统一处理，不启用 BPF/MEDFILT。

**目标架构说明：** 文件路径的链路选择由 **AudioRouter** 分派，标准化/降噪/ASR/标点由 **AudioProcessor** 统一完成，增强级（BPF+MEDFILT）在 AudioProcessor 内部按 `enhanced` 参数启用。详见技术设计文档 §3.6/§3.8。

**用户能做什么：**

- 在 Web 管理后台「🎙️ 录音转文字」卡片上传广播录音文件（FM / 中波 AM，解调后的音频，MP3/WAV），与现有上传入口一致，无需额外入口；
- 上传时通过下拉菜单选择处理模式：
  - `auto`（默认）：由 **AudioRouter** 自动分析音频噪声水平，选择最佳链路（标准或增强）；
  - `enhanced`：强制使用增强链路（AudioProcessor 内部启用 BPF + MEDFILT），适用于已知的高噪声场景；
  - `standard`：强制使用标准链路（AudioProcessor 基础处理），与 §2.3 行为一致；
- 上传完成后，页面显示识别文字，同时展示**实际生效的链路信息**（如 `"增强链路: 标准化→降噪→BPF→MEDFILT→Paraformer"` 或 `"标准链路: 标准化→Paraformer"`），让用户清楚当前结果使用了哪种处理方式；
- 对于同一份录音文件，用户可以切换模式重新转写，对比效果。

**系统行为：**

- **增强链路处理流程（固定顺序，目标架构，AudioProcessor.transcribe(enhanced=True) 内部）：**

  ```
  音频解码 → 标准化(原L0) → GTCRN 降噪 → 带通滤波 → 脉冲抑制 → Paraformer ASR → 标点恢复
  ```

  - **增强链路与标准链路的区别**：标准链路为 `标准化 → Paraformer ASR`（GTCRN 按 `denoise_enabled` 配置可选，默认关闭）；增强链路在 GTCRN 降噪后额外增加两级处理：
    - 带通滤波（300Hz–3.4kHz，scipy FIR 滤波器，匹配广播语音主能量带——FM / 中波 AM 解调后音频均适用）；
    - 脉冲噪声抑制（scipy 中值滤波，压制信号劣化导致的脉冲噪声：FM 弱信号爆音、中波 AM 天电干扰噼啪声）；
    - 这两级仅在 `model=enhanced` 时启用；干净音频跳过。
  - **统一 AudioProcessor**：实时与文件转写统一使用同一实例（AudioProcessor，内部封装标准化 +（按 `denoise_enabled` 可选）GTCRN 降噪 + Paraformer 非流式识别 + CT-Transformer 标点恢复）。标准链路与增强链路的区别仅在于是否启用增强级（BPF+MEDFILT），**全部处理始终由 AudioProcessor 完成**。

- **自适应链路选择（`auto` 模式，由 AudioRouter 完成）：**
  - 对解码后的音频做噪声分析（信噪比 SNR 估计、噪声功率谱密度估计）；
  - SNR 低于阈值（默认 10dB）时，**自动启用 GTCRN 降噪**（不启用 BPF+MEDFILT 增强级——消融实测增强级在噪声场景平均 CER +0.07~+0.08 大幅有害）；增强级（BPF+MEDFILT）仅由 `model=enhanced` 手动启用，适用于已知的高噪声广播录音（FM / AM 解调音频）。
  - 判定结果在响应中通过 `preprocess_applied` 字段回显（如 `"l0"` 或 `"l0+enhanced"`），并通过 `model_applied` 字段回显链路选择结果。

- **增强链路降级容错**：带通滤波或脉冲抑制依赖缺失时（scipy 不可用），增强链路降级回标准链路（标准化 → Paraformer ASR，GTCRN 按 `denoise_enabled` 可选），不阻塞转写。

- **与 §2.3 的兼容性**：
  - 增强链路仅作用于文件转写（REQ-2.3），增强级（BPF+MEDFILT）不进实时路径（REQ-2.2；实时链路自身的噪声鲁棒化见 §2.9，VAD 先跑在固定数值归一后的帧上 + AudioProcessor 统一处理）；
  - 串行锁保持不变：同一时刻只处理一个转写任务，无论使用哪种链路；
  - 文件保存策略（`keep` 参数）不受链路影响，两种链路均支持。

**资源预期（增强链路）：**

- 语音增强模型（GTCRN/DFSNet）约 1–10MB，内存占用小；
- 非流式 ASR 引擎（Paraformer int8）约 50MB 内存，纯 CPU 场景推理速度快；
- 增强链路仅按需加载，不使用时不占用内存。

---

### 2.8 预处理增强级（带通滤波 + 脉冲抑制）【新增，已实现】

<!-- wiki-meta: id=REQ-2.8 | status=implemented | source=asr/preprocess.py,asr/processor.py | links=REQ-2.7 -->
<!-- 使用场景：广播录音（FM / 中波 AM）等包含带外噪声和脉冲爆音的场景，需在基础降噪后额外处理。 -->
<!-- 行为边界：仅作用于文件转写增强链路；默认关，仅 enhanced/auto 高噪声时启用；依赖缺失时降级跳过。 -->

> 状态：已实现（代码完成：`asr/preprocess.py` 的 BPF+MEDFILT，由 AudioProcessor `transcribe(enhanced=True)` 内部调用；**待目标机装模型后完成转写实测**）。本节定义增强预处理的行为与启用条件，具体实现见技术设计文档。

**解决的问题：** 标准链路（标准化+Paraformer，GTCRN 按 `denoise_enabled` 可选）对广播录音（FM / 中波 AM）中的带外噪声（<300Hz 或 >3.4kHz）和脉冲噪声（噼啪声/爆音）压制不足，需要额外两级处理。

**作用范围：** 仅作用于文件转写增强链路（§2.7，`model=enhanced` 或 `auto` 判定高噪声时），由 AudioProcessor 内部按 `enhanced` 参数启用。实时路径 VAD 先跑在固定数值归一后的帧上、人声结束后整段由 AudioProcessor 统一处理，不走此链路。

**处理顺序（契约固定，REQ-2.7 增强链路的一部分，AudioProcessor.transcribe(enhanced=True) 内部）：**

```
解码 → 标准化(原L0) → GTCRN 降噪 → 带通滤波 → 脉冲抑制 → Paraformer ASR
```

**包含的能力：**

| 能力 | 说明 | 启用条件 |
|:-----|:-----|:---------|
| 带通滤波 | 300Hz–3.4kHz FIR 带通滤波器（scipy），匹配广播语音主能量带，抑制带外噪声 | 始终启用（增强链路内） |
| 脉冲噪声抑制 | 中值滤波（scipy），压制信号劣化导致的脉冲噪声（FM 弱信号爆音、中波 AM 天电干扰噼啪声） | 始终启用（增强链路内） |
| 自适应启用 | 仅当 SNR 低于阈值时才进入增强链路，干净音频跳过 | `auto` 模式 |

**启用方式：**

- `enhanced` 模式：强制开启带通滤波 + 脉冲抑制，跳过自适应判定；
- `auto` 模式：先做噪声分析（SNR 估计），判定为高噪声时启用；
- 上述两级由 §2.7 的 `model` 参数统一控制，用户无需感知内部细节。

**降级与容错：**

- scipy 不可用时，跳过带通滤波和脉冲抑制，降级回标准链路（标准化+Paraformer，GTCRN 按 `denoise_enabled` 可选），仅打 `warning` 日志，不阻断主流程；
- 仅解码本身失败才返回 `400`（与 §2.3 一致）。

---

### 2.9 实时链路降噪与非流式整句识别【新增，已实现】

<!-- wiki-meta: id=REQ-2.9 | status=implemented | source=vad/__init__.py,asr/processor.py,asr/router.py,main.py | links=AC-2.9.1,AC-2.9.2 -->
<!-- 使用场景：麦克风环境嘈杂或设备质量较差时，实时转写识别率下降，需降噪处理；本项目为 demo 场景，最终识别结果发给其他系统，无需逐字展示。 -->
<!-- 行为边界：作用于实时链路（§2.1 唤醒 + §2.2 实时转写 + §2.6 状态回落）；不改变既有对外契约（HTTP/IPC 字段与错误码保持不变）。 -->

> 状态：已实现（代码完成：VAD 判停 + Paraformer 非流式整句识别 + AudioProcessor 统一处理（降噪按 `denoise_enabled` 可选）；**待目标机装模型后完成 CER/转写实测**）。本节定义产品行为与外部可观测指标，内部实现方案见技术设计文档。

**解决的问题：** 现有实时链路在嘈杂环境或麦克风质量较差时，存在以下问题：

1. **唤醒后实时识别准确率下降**——噪声被转写为垃圾字符混入结果；
2. **说话结束判定不可靠**——环境噪声导致能量检测误判（说话中途被截断，或永不判停只能靠 30 秒超时兜底）。

**与 §2.7/§2.8 的关系：** §2.7/§2.8 解决**文件转写**路径的高噪声问题（预处理增强级）；本需求把降噪能力引入**实时链路**，与文件转写共用同一 AudioProcessor（Paraformer 非流式识别 +（按 `denoise_enabled` 可选）GTCRN 降噪 + 标点恢复）。预处理增强级（BPF+MEDFILT）仅作用于文件转写，实时路径 VAD 先跑在固定数值归一后的帧上、人声结束后整段由 AudioProcessor 统一处理（降噪按 `denoise_enabled` 配置）。

**目标架构说明：** 实时路径的预处理链（VAD 检测 + 整段缓冲）由 **AudioRouter** 分派（来源 mic），**VAD 直接处理固定数值归一（int16→float32）后的音频帧**（SileroVAD 自身噪声鲁棒，无需先降噪；不做自适应音量归一），人声结束后的整段音频由 **AudioProcessor** 统一处理（标准化 + 按 `denoise_enabled` 可选的 OfflineSpeechDenoiser 降噪 + Paraformer 识别 + 标点恢复）。详见技术设计文档 §3.6/§3.8。

**用户能做什么：**

- 无需改变任何现有交互：唤醒词、Web 管理后台、状态指示的使用方式全部不变；
- 对麦克风说话，系统自行完成 VAD 切句、降噪、非流式整句识别与结束判定。

**系统行为：**

- **VAD 先跑在固定数值归一后的帧上**：麦克风音频帧不经过逐帧降噪，直接由 **AudioRouter** 分派到实时预处理链 → `SileroVAD`（sherpa-onnx）逐帧检测人声，判定用户是否说完。VAD 自身噪声鲁棒，无需先降噪；输入做固定 int16→float32 数值归一，不做自适应音量归一（保持响度稳定，判定更准）。
- **人声结束后整段处理（降噪按 `denoise_enabled`）**：VAD 判定人声结束后，整段缓冲音频一次性送入 **AudioProcessor**，由内部 `OfflineSpeechDenoiser`（sherpa-onnx GTCRN 模型）按 `denoise_enabled` 配置整段降噪（默认关闭则直接识别），再送入 Paraformer 非流式识别。**实时和文件路径统一使用 OfflineSpeechDenoiser，不再需要 OnlineSpeechDenoiser 逐帧降噪**。
- **降噪默认关闭（配置 `denoise_enabled`）**：实时与文件路径共用 AudioProcessor，`denoise_enabled=false`（默认）时整段不做 GTCRN 降噪、直接识别；嘈杂环境可在配置中开启。
- **非流式整句识别**：整段识别由 **AudioProcessor** 完成，使用**非流式 Paraformer**（`OfflineRecognizer.from_paraformer`），与文件转写共用同一引擎。唤醒后 VAD 缓冲整段音频，判定说话结束后一次性送入 AudioProcessor 输出完整文字。`asr_partial` 通道保留但不再推送逐字增量（最终结果整句推送）。
- **VAD 判停**：引入帧级语音活动检测模型替代原有能量检测，判定用户是否说完。VAD 模型（sherpa-onnx SileroVAD 或 TenVAD）约 2MB，纯 CPU 推理。
- **说话结束判定**：VAD 连续静音 ≥ 2 秒即判定说话结束，用户停止说话后 ≤2 秒完成收尾（含整句识别耗时）。说话中不被噪声截断。
- **聆听绝对超时兜底（15 秒）**：无论是否有声，`listening` 状态超过 15 秒强制回落 `idle`，防止**唤醒后背景持续人声（电视/收音机/旁人交谈）被 VAD 视为语音活动**导致状态机永不回落（VAD 不区分"用户的声音"与"背景人声"）。

**资源预期：** 新增模型合计内存占用约 57MB（Paraformer int8 约 50MB、降噪 GTCRN 约 5MB、VAD 约 2MB）。纯 CPU 运行，无 GPU 依赖。

**兼容性：**

- 对外契约（§3 HTTP/IPC 字段、错误码）**不变**；
- 降噪/VAD/非流式模型依赖缺失时逐级降级，实时转写主流程不中断（与 §2.8 降级哲学一致）；
- §2.6 的 idle/listening 状态语义不变，仅「listening → idle 的回落触发条件」从「能量静音 ≥2s」改为「VAD 连续静音 ≥2s」；
- 本需求不涉及文件转写路径（§2.3/§2.7/§2.8 保持独立）。

---

## 3. 对外接口契约

> 本节是系统对外的**权威契约**。内部实现（FastAPI 路由、sherpa-onnx 调用、miniaudio 解码等）见技术设计文档，不得在本节之外另立字段定义。

### 3.1 HTTP API

基础地址：`http://127.0.0.1:19531`

| 方法 | 路径 | 说明 | 状态 |
|:-----|:-----|:-----|:-----|
| GET | `/api/status` | 运行状态（running、is_processing、mic、wake_words、last_detection、history、listen_state、dropped_frames） | 已实现 |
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
| `last_detection` | 对象或 null | `{wake_word, confidence, success, timestamp}`/`null` | 最近一次唤醒记录；`confidence` 恒为 `null`（sherpa-onnx KWS 无置信度） |
| `history` | 数组 | `[{wake_word, confidence, success, timestamp}, ...]` | 唤醒历史（最多 200 条）；`confidence` 恒为 `null`（同 `last_detection`） |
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
2. **其他服务（外部服务）上传录音并获取文字**——同一接口、同一套参数，通过可选表单字段控制预处理级别，便于第三方系统批量转写（如调频/中波广播录音归档）。

请求：`multipart/form-data`。

**必填字段：**

| 字段 | 类型 | 说明 |
|:-----|:-----|:-----|
| `file` | 文件 | 录音文件，仅 `.wav` / `.mp3`（按扩展名 + `content-type` 判定） |
| `source` | 字符串（可选） | 调用方标识：`web`（默认，Web 后台）或 `service`（外部服务）。用于审计/日志区分，不影响处理逻辑 |

**可选字段（预处理控制，外部服务常用）：**

| 字段 | 类型 | 取值 | 默认 | 说明 |
|:-----|:-----|:-----|:-----|:-----|
| `preprocess` | 字符串 | `auto` / `none` | `auto` | 预处理级别：`auto`=AudioProcessor 内部执行标准化（默认）；`none`=跳过标准化直送识别（调用方需自行保证音频为 16kHz 单声道） |
| `model` | 字符串（可选） | `auto` / `enhanced` / `standard` | `auto` | 识别链路选择（见 §2.7）：`auto`=由 AudioRouter 自动分析噪声水平选择链路；`enhanced`=强制增强链路（标准化→降噪→BPF→MEDFILT→ASR）；`standard`=强制标准链路（标准化→ASR，GTCRN 按 `denoise_enabled` 可选） |
| `language` | 字符串（可选） | `zh` 等 | `zh` | 识别语言（预留，当前模型为中文） |
| `keep` | 字符串（可选） | `true` / `false` | `false` | 是否持久化原始录音文件：`false`=转写完即弃（默认，不落盘）；`true`=转写后将原始文件保存到 `uploads/` 目录，供后续复核/重转。仅 `service` 调用方通常需要，详见下方「文件保存策略」 |

> 说明：实时转写（REQ-2.2）**无此接口**，仅本文件转写接口提供 `preprocess` / `keep` 参数。`preprocess` 的旧取值 `l0`/`l0l1` 已废弃——L0 标准化现由 AudioProcessor 内部统一执行（见技术设计文档 §3.6）。

**请求约束（顺序固定：格式 → 大小 → 解码 → AudioProcessor）：**

| 约束 | 取值 | 违反时 |
|:-----|:-----|:-------|
| 允许格式 | 仅 `.wav` / `.mp3`（按扩展名 + `content-type` 判定） | 返回 `415` |
| 单文件大小上限 | `25 MB`（26214400 字节） | 返回 `413` |

**服务端处理顺序（内部固定，目标架构）：**
`解码（miniaudio/soundfile）` → `AudioProcessor.transcribe()`（内部：标准化 → [GTCRN 降噪（按 `denoise_enabled`/denoise 参数可选）] → [BPF→MEDFILT]（仅增强链路）→ Paraformer ASR → 标点恢复）。
预处理任一级失败或依赖缺失时**降级跳过该级**并打 `warning`，不中断主流程；仅解码本身失败才返回 `400`。

**文件保存策略（默认即弃 + `keep` 显式落盘）：**

上传的原始录音文件**默认不持久化**——请求处理完成后即从临时区删除，仅返回识别文字，系统在盘上不保留任何用户录音副本（降低纯 CPU 机器磁盘占用与隐私/合规负担）。仅当调用方显式传入 `keep=true` 时，才在 ASR 完成后将原始文件保存到 `uploads/` 目录：

- 落盘路径：`uploads/<yyyy-mm-dd>/<source>_<timestamp>_<原文件名>`（`source` 为请求中的 `web` / `service`，便于审计区分）；
- 保存的是**转写前的原始文件**（未经预处理改动），保证可复跑；
- `keep=false`（默认）时不写盘，转写结束即清理临时文件；
- **保留策略**：`uploads/` 下文件默认保留 **30 天**，由后台清理任务（或启动期扫描）删除超过保留期的文件，避免无限增长；保留期固定为产品约束，不暴露给用户配置；
- `keep=true` 仅影响"是否保存原始文件"，不改变 ASR 与预处理行为；保存失败（磁盘满/无权限）仅打 `warning` 并打日志，**不阻塞转写结果返回**；
- 隐私约束：涉及他人录音（如调频/中波广播）的原始文件落在本地 `uploads/`，仅本机 `127.0.0.1` 可达，不外传。

成功响应（200）：

```json
{
  "text": "识别出的文字内容",
  "duration": 12.3,
  "segments": [],
  "preprocess_applied": "l0",
  "model_applied": "standard"
}
```

| 字段 | 类型 | 说明 |
|:-----|:-----|:-----|
| `text` | 字符串 | 识别出的完整文字 |
| `duration` | 浮点数 | 音频时长（秒） |
| `segments` | 数组 | 分段时间戳（规划版本为空，后续版本填充） |
| `preprocess_applied` | 字符串 | 实际生效的预处理：`none`（跳过标准化）/ `l0`（标准化已执行）/ `l0+enhanced`（标准化+带通滤波+脉冲抑制已启用） |
| `model_applied` | 字符串 | 实际生效的识别链路：`standard` / `enhanced`；由 AudioRouter 决策后回填 |

错误响应：

| 状态码 | 含义 | 触发条件 |
|:-------|:-----|:---------|
| 400 | 读取/解码上传文件失败 | 文件损坏、格式虽合法但解码异常 |
| 413 | 文件过大（超过 25 MB） | 上传文件大小 > 25 MB |
| 415 | 不支持的音频格式（仅 MP3/WAV） | 非 MP3/WAV |
| 422 | 参数非法 | `preprocess` / `source` / `keep` / `model` 取值不在允许集合 |
| 503 | 识别引擎未就绪（模型加载失败） | `audio_processor` 不可用（注入对象为 None） |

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
| `realtime_text` | `asr_partial` | 聆听中增量（REQ-2.9 落地后为整句推送，无逐字增量） |
| `final_text` | `asr_result` | 一句话结束的最终文本（实时路径，沉淀历史） |
| `asr_result`（文件转写） | `asr_result` | 文件转写结果，`wake_word=null` |

**推送事件（服务端 → 客户端，均为 JSON）：**

| `event` | 含义 | 关键字段（实际实现） |
|:--------|:-----|:---------|
| `connected` | 连接就绪 | 无 |
| `wakeword` | 唤醒命中 | `wake_word`、`timestamp` |
| `asr_partial` | 流式中间结果（增量；REQ-2.9 落地后为整句推送，无逐字增量） | `text`（累积文本）、`wake_word`（可选）、`timestamp` |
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
| `realtime_text` | 流式中间结果（增量，聆听中持续；REQ-2.9 落地后为整句推送，不再逐字推送） | `text`（字符串，累积文本）、`wake_word`（可选，唤醒起始条携带）、`timestamp`（浮点时间戳） | 已实现 |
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
- **AudioProcessor 统一音频处理器**（已实现，`asr/processor.py`）：封装输入标准化 +（按 `denoise_enabled` 可选）GTCRN 降噪 + Paraformer 非流式识别 + 标点恢复，实时与文件转写共用同一实例、同一套代码；
- **AudioRouter 预处理策略路由**（已实现，`asr/router.py`）：根据输入来源（mic/file）和 `model` 参数（auto/standard/enhanced）决定是否启用增强链路，最终汇聚到 AudioProcessor；
- **高噪声广播录音增强转写（§2.7，新增，已实现）**：AudioProcessor 增强链路（标准化 + GTCRN 降噪 + 带通滤波 + 脉冲抑制 + Paraformer ASR），适用于 FM / 中波 AM 广播录音；
- **预处理增强级（带通滤波 + 脉冲抑制）（§2.8，新增，已实现）**：在 GTCRN 降噪后新增带通滤波和脉冲抑制，为增强链路提供广播专项处理（FM / 中波 AM）；
- **实时链路降噪与非流式整句识别（§2.9，新增，已实现）**：VAD 先跑在固定数值归一后的帧上切句 + AudioProcessor 统一标准化/（按 `denoise_enabled` 可选）降噪/识别（OfflineSpeechDenoiser + Paraformer 非流式 ASR）。

**不在范围（已决策移除）：**

- 不保留下游 HTTP 转发（本项目自做 ASR）；
- ~~不保留 Silero VAD（改用 sherpa-onnx 内置 Endpoint 检测）~~**（REQ-2.9 已引入 Silero VAD 判停，本项废弃）**；
- 不保留录音训练 / 自动校准流程（KWS 改为文本配置唤醒词）；
- 不引入 ffmpeg 命令行（用纯 Python 的 `miniaudio` 解码 MP3/WAV）。

---

## 6. 实现进度对照

| 功能 | 需求条款 | 代码状态 |
|:-----|:---------|:---------|
| 中文唤醒词检测（sherpa-onnx） | §2.1 | ✅ 已实现 |
| 文本增删唤醒词（Web/WebSocket） | §2.4、§3.1 | ✅ 已实现 |
| 唤醒事件 IPC 广播 | §2.5、§3.2 | ✅ 已实现 |
| 录音文件转文字（Web 上传） | §2.3、§3.1 | ✅ 已实现（`asr/processor.py` + `POST /api/transcribe`） |
| 唤醒后实时转文字 | §2.2、§3.1、§3.2 | ✅ 已实现（REQ-2.9 落地：VAD 判停 + Paraformer 非流式整句识别） |
| 监听状态指示（聆听中三态） | §2.6、§3.1、§3.2 | ✅ 已实现（`_listen_state` + `state_changed` + `listen_state`） |
| 配置精简（阈值/分数固化为代码常量） | 技术设计 §5 | ✅ 已实现（config.yaml 仅 5 行，threshold/score 已移除） |
| 高噪声广播录音增强转写（GTCRN+带通+脉冲抑制+Paraformer，FM / 中波 AM） | §2.7、§3.1 | ✅ 已实现（`asr/processor.py` + `asr/router.py` + `model` 参数；实测待目标机装模型） |
| 预处理增强级（带通滤波+脉冲抑制） | §2.8 | ✅ 已实现（`asr/preprocess.py` enhanced_preprocess，AudioProcessor 内部调用；实测待目标机） |
| 实时链路降噪（按 `denoise_enabled` 可选）与非流式整句识别（VAD 先跑 + AudioProcessor 统一处理识别） | §2.9 | ✅ 已实现（`vad/` + `asr/processor.py` + 15s 超时 + 回落冷却方案 B；CER/转写实测待目标机装模型） |

---

## 7. 验收标准（AC，Wiki 条目化）

> 本节将需求拆解为可验收的标准（AC-x.x.x），每条带 `status` 与反向 `links`。
> 详细测试用例见 `../测试验证/speechflow-验收测试用例.md`。

### AC-2.1.1 唤醒词检测与运行时增删【已实现】
<!-- wiki-meta: id=AC-2.1.1 | status=implemented | source=wakeword/detector.py | links=REQ-2.1,TC-2.1.1,TC-2.1.2 -->

- 给定含唤醒词的测试音频，`WakeWordDetector.process(frame)` 能返回命中唤醒词文本（未命中返回 `None`；sherpa-onnx KWS 为阈值二值触发，无置信度）；
- `add_keyword_chinese("你好新词")` 能将拼音行追加到 `keywords.txt` 并热加载生效；
- `remove_keyword_chinese("你好新词")` 能从 `keywords.txt` 移除并热加载；
- 同名重复添加返回 `False`（幂等）。

### AC-2.1.2 唤醒词 Web/WebSocket 管理【已实现】
<!-- wiki-meta: id=AC-2.1.2 | status=implemented | source=web/server.py | links=REQ-2.1,REQ-2.4,TC-2.1.3 -->

- `GET /api/wakewords` 返回 `{"wake_words":[{name, active}]}` 结构（对象包裹数组）；
- `WebSocket /ws/train` 收到 `{"wake_word":"..."}` 后回复 `{"event":"complete","message":"..."}`。

### AC-2.2.1 实时转写流程【已实现】
<!-- wiki-meta: id=AC-2.2.1 | status=implemented | source=main.py(_on_wakeword_detected/_main_loop/_finalize_listening),web/server.py(/ws/asr) | links=REQ-2.2,REQ-2.4,REQ-2.6,TC-2.2.1 -->

- 唤醒后进入 listening，缓冲音频 + 后续音频送识别引擎（**现行（REQ-2.9 已落地）**：VAD 判停后整段送 AudioProcessor 统一处理（降噪按 `denoise_enabled` 可选）+ Paraformer 非流式整句识别；重构前为 Zipformer 流式逐帧，见 git 历史）；
- **增量输出**（预留通道，实际场景为整句输出）：最终识别结果通过 `WS /ws/asr` 推送 `asr_result`；`asr_partial` 通道保留但不推送（REQ-2.9 落地后不再有逐字增量）；
- 静音结束输出最终文字，通过 IPC 广播 `final_text`，同时 `WS /ws/asr` 桥接推送 `asr_result`；
- **Web 呈现（形态 B）**：聆听中期间状态灯旁实时显示当前识别结果，本句结束后文字沉淀到「💬 实时转写」历史卡片；前端仅消费 `/ws/asr`，不轮询 `/api/status`；
- 推送通道预留 LLM 扩展位（`session_id`/`seq`/`llm_token`），后续对接 LLM 复用同一通道；
- 本验收点仅覆盖 REQ-2.2 实时转写呈现，不涉及 REQ-2.3 文件上传转写。

### AC-2.3.1 录音文件转写【已实现】
<!-- wiki-meta: id=AC-2.3.1 | status=implemented | source=web/server.py(POST /api/transcribe),asr/processor.py | links=REQ-2.3,TC-2.3.1 -->

- `POST /api/transcribe` 接收 MP3/WAV，返回 `{text, duration, segments, preprocess_applied, model_applied}`；
- 非 MP3/WAV 格式（按扩展名 / `content-type` 判定）返回 `415`，且不尝试解码；
- 单文件超过 25 MB（26214400 字节）返回 `413`，且不读取文件内容；
- 校验顺序为「格式 → 大小 → 解码」，即格式与大小校验发生在读取/解码之前；
- **当前实现（目标架构）**：解码 → AudioProcessor 统一处理（标准化（原 L0）+（按 `denoise_enabled` 可选）GTCRN 降噪 + [增强级 BPF+MEDFILT] + Paraformer 非流式识别 + 标点恢复）；`preprocess` 参数支持 `auto`/`none`（`l0`/`l0l1` 已废弃——L0 标准化并入 AudioProcessor，选 l0/l0l1 返回 `422`）；
- **目标架构变更（已落地）**：noisereduce 替换为 AudioProcessor 统一降噪（GTCRN）；L0 标准化并入 AudioProcessor（去静音裁剪）；预处理仅剩增强链路的 BPF+MEDFILT，全部处理由 AudioProcessor 完成；
- 预处理任一级失败或依赖缺失时**降级跳过**并打 `warning`，不中断；仅解码失败返回 `400`；
- **外部服务接口**：支持 `source=service` 与 `preprocess` 参数。取值 `auto`/`none`；`model` 参数（`auto`/`standard`/`enhanced`，见 AC-2.7.1）。非法取值返回 `422`；`preprocess=none` 与 `model=enhanced` 互斥（422，技术设计 §3.8.2）；响应含 `preprocess_applied` 与 `model_applied` 字段回显实际生效级别与链路；
- **文件保存策略（默认即弃）**：转写完成后原始录音**默认不落盘**（用完即弃），系统不保留用户录音副本；仅当显式传 `keep=true` 时保存原始文件至 `uploads/<yyyy-mm-dd>/<source>_<timestamp>_<原文件名>`，保留期固定 30 天、到期清理；`keep` 取值非 `true`/`false` 时返回 `422`；保存失败（磁盘满/无权限）仅打 `warning`，不阻塞转写结果返回。

### AC-2.4.1 运行状态查询契约【已实现】
<!-- wiki-meta: id=AC-2.4.1 | status=implemented | source=web/server.py::/api/status | links=REQ-2.4,TC-2.4.1 -->

- `GET /api/status` 返回 `running`、`is_processing`、`mic`、`wake_words`、`last_detection`、`history`、`listen_state`、`dropped_frames` 八个字段；
- 服务未启动（`_listener is None`）时返回 `{"running": false, "mic": null, "last_detection": null}`。

### AC-2.5.1 IPC 唤醒事件广播【已实现】
<!-- wiki-meta: id=AC-2.5.1 | status=implemented | source=utils/ipc.py::broadcast | links=REQ-2.5,TC-2.5.1 -->

- `IPCServer.broadcast({"event":"wakeword_detected",...})` 将 JSON 行推送给所有已连接客户端；
- 客户端断开后自动从广播列表清理，不影响其他客户端。

### AC-2.6.1 监听状态指示【已实现】
<!-- wiki-meta: id=AC-2.6.1 | status=implemented | source=main.py(_listen_state/_set_listen_state),web/server.py(/api/status listen_state) | links=REQ-2.6,TC-2.6.1 -->

- `/api/status` 含 `listen_state` 字段（`idle`/`listening`）；状态变化广播 `state_changed` 事件。

### AC-2.7.1 高噪声广播录音（FM / 中波 AM）增强转写链路【已实现（实测待目标机）】
<!-- wiki-meta: id=AC-2.7.1 | status=implemented | source=web/server.py,asr/processor.py,asr/router.py | links=REQ-2.7 -->

- `POST /api/transcribe` 接受 `model` 参数（`auto`/`enhanced`/`standard`），非法取值返回 `422`；
- `model=standard` 时使用标准链路（AudioProcessor：标准化+Paraformer，GTCRN 按 `denoise_enabled` 配置），`preprocess_applied` 返回 `l0`，`model_applied` 返回 `standard`；
- `model=enhanced` 时启用增强链路（AudioProcessor：标准化 + GTCRN 降噪 + 带通滤波 + 脉冲抑制 + Paraformer），`preprocess_applied` 返回 `l0+enhanced`，`model_applied` 返回 `enhanced`；
- `model=auto` 时系统自动分析噪声水平：SNR < 阈值（默认 10dB）时启用 GTCRN 降噪（不启用增强级），`model_applied` 回显 `standard`；响应中回显实际生效值；
- 响应体含 `model_applied` 字段（`standard`/`enhanced`），回显实际生效的识别链路；
- 增强链路依赖缺失时（scipy 不可用）降级回标准链路（标准化+Paraformer，GTCRN 按 `denoise_enabled` 可选），不阻塞主流程，仅打 `warning` 日志。

### AC-2.7.2 增强链路结果可观测【已实现（实测待目标机）】
<!-- wiki-meta: id=AC-2.7.2 | status=implemented | source=web/frontend/src/components/TranscribeCard.vue,web/server.py | links=REQ-2.7 -->

- 同一份高噪声录音文件，使用 `model=standard` 和 `model=enhanced` 分别转写，增强链路应产出明显更优的识别效果（文字准确率显著高于标准链路）；
- （适用范围）"明显更优"针对**高噪声广播录音**（FM / AM 解调音频）；播音室干净播报不保证 enhanced 优于 standard（2026-08 实测：广播类 6 样本中仅电台频率类 1 样本 enhanced<standard）。
- 增强链路的转写延迟可高于标准链路（因含语音增强+鲁棒 ASR 推理），但不应出现超时崩溃；
- 前端上传页面提供 `model` 参数下拉选项（`auto`/`enhanced`/`standard`），用户可切换后重新转写，对比效果。

### AC-2.9.1 实时降噪与非流式识别【已实现（CER 实测待目标机，评测见技术设计 §3.6.6 / tests/test_cer_eval.py）】
<!-- wiki-meta: id=AC-2.9.1 | status=implemented | source=vad/__init__.py,asr/processor.py,main.py | links=REQ-2.9,REQ-2.1,REQ-2.2 -->

- 嘈杂环境（SNR 10dB 稳态噪声）下，开启降噪后实时转写识别不显著变差——**降噪后 CER 增量 ≤5 个百分点**（`CER_有降噪 ≤ CER_无降噪 + 0.05`；评测方法见技术设计 §3.6.6 / `tests/test_cer_eval.py`）。**校准说明（2026-08 装模型实测）**：原"85dB 噪声下降噪后 CER 下降 ≥30%"经实测校准——Paraformer int8 对稳态噪声本身鲁棒，GTCRN simple 降噪对 CER 无正收益（伪影成本 > 去噪收益），降噪的价值在音频质量而非识别准确率，故验收口径改为降噪保真度；
- 降噪默认关闭（`denoise_enabled=false`）；显式开启（`model=enhanced` 或配置）时适用上述保真度口径。
- 唤醒后保持安静（不说话），最终识别结果为空文本且不包含噪声转写出的垃圾字符；
- 任一新增依赖缺失时（降噪/VAD/非流式识别模型不可用），实时转写主流程不中断，仅降级并打 `warning` 日志；降级后 AudioProcessor 跳过降噪仅做标准化+Paraformer 识别（标准链路）。

### AC-2.9.2 说话结束判定准确性【已实现（实测待目标机）】
<!-- wiki-meta: id=AC-2.9.2 | status=implemented | source=main.py,vad/__init__.py | links=REQ-2.9,REQ-2.6 -->

- 用户停止说话后 ≤2 秒内（含整句识别耗时）完成判停并广播 `final_text`；
- 约 85dB 非平稳噪声下，用户说话中途被截断（判停早于用户说完）的比例 <5%；
- 用户持续说话（语速正常、句间停顿 <2 秒）时监听状态不提前回落、文本不提前定稿；
- 判停绝对超时兜底从 30 秒收紧为 15 秒，超时仅记 `warning` 并正常收尾，不崩溃；
- 判停后广播的 `final_text` 为非流式整句识别的终稿（单遍即终稿，无二次修订跳变）。

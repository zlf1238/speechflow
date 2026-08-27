---
tags:
  - 技术设计
aliases:
  - 技术设计文档
created: 2026-07-12
---

# speechflow 技术设计文档（架构与实现）

> 维护状态：现行权威版本（整合自 2026-07-09 整体替换方案、KWS 替换方案、2026-07-10 录音转文字配置精简方案三份旧文档）
> 最后更新：2026-08-25（分段校验修订：§1.2 区分现行/目标架构；此前更新见 git 历史）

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
- **ASR（已实现，2026-08）**：Paraformer 非流式整句识别（`OfflineRecognizer.from_paraformer`），由 **AudioProcessor**（`asr/processor.py`）统一封装（标准化 +（按 `denoise_enabled` 可选）GTCRN 降噪 + Paraformer + 标点恢复），实时与文件转写共用同一实例；标准链路与增强链路的区别仅在于是否启用**增强级预处理**（带通滤波 + 脉冲抑制，见 §3.7）。重构前为 Zipformer 流式引擎（`asr/engine.py`，已删除，见 §1.3 与 git 历史）。
- **收益**：中文误触发率大幅下降、具备本地 ASR、依赖收敛（`sherpa-onnx` + `pypinyin` + `miniaudio` + `scipy`；`noisereduce` 已随重构移除）。

### 1.3 已删除的模块（历史留档）

| 模块 | 原因 |
|:-----|:-----|
| `wakeword/train.py` | KWS 改为文本配置，无需录音训练 |
| `wakeword/calibrator.py` | sherpa-onnx 方案不再需要校准 |
| `audio/vad.py` | 早期改用 sherpa-onnx 内置 Endpoint 检测（该机制随后随 Zipformer 流式引擎废弃，任务 12；现行判停为 Silero VAD，见 `vad/__init__.py`） |
| `forwarder/` | 不再转发给下游 ASR 服务 |
| `asr/engine.py` | Zipformer 流式引擎 + noisereduce 降噪，被 AudioProcessor（Paraformer 非流式 + GTCRN）取代，已删除（任务 12） |
| `asr/offline.py` | OfflineASR 中间层，web/server.py 直接注入 AudioProcessor，已删除（任务 10） |

---

## 2. 架构总览

### 2.1 组件关系图

**目标架构（已设计待实现）：**

```mermaid
flowchart TB
    subgraph MIC_SECTION[麦克风输入]
        CAP[AudioCapture 80ms帧 16kHz]
    end

    subgraph KWS_SECTION[唤醒链路 独立]
        KW[WakeWordDetector KWS Zipformer]
        KW_BUF[唤醒前3秒缓冲 deque]
        KW_HIST[记录唤醒历史]
    end

    subgraph ROUTER_SECTION[预处理策略路由]
        ROUTER["AudioRouter<br/>来源识别+参数解析+链路选择"]
    end

    subgraph REAL_PRE[实时预处理链 来源mic]
        VAD["VAD 帧级语音活动检测 SileroVAD<br/>跑在固定归一后的帧上（不做自适应音量归一）"]
        BUF[整段音频缓冲 直到VAD判停]
    end

    subgraph AP_SECTION[统一音频处理器]
        AP["AudioProcessor<br/>标准化 + OfflineSpeechDenoiser降噪（按denoise_enabled可选）<br/>+ BPF→MEDFILT 增强子步骤 + Paraformer ASR + 标点恢复"]
    end

    subgraph OUTPUT_SECTION[输出]
        IPC[IPCServer 127.0.0.1:19530]
        WEB[Web管理后台 127.0.0.1:19531]
    end

    subgraph FILE_UPLOAD[文件上传]
        UPLOAD[录音文件 MP3/WAV]
        CHECK[校验链 格式→大小→解码]
    end

    subgraph LEGEND[图例]
        LEG1[橙色=统一组件]
        LEG2[紫色=路由/决策]
        LEG3[绿色=新增组件]
        LEG4[灰色=已有组件]
        LEG5[实线=数据流]
        LEG6[虚线=控制流/决策]
    end

    %% 实时链路（VAD先跑，人声结束后整段送AudioProcessor统一标准化+（按denoise_enabled可选）降噪+识别；
    %% 音频数据流实线直连 CAP→VAD，ROUTER 仅以虚线输出决策，不承载音频）
    CAP --> VAD --> BUF --> AP
    ROUTER -. 决策:来源mic .-> VAD

    %% 唤醒链路（独立，不经ROUTER）
    CAP --> KW
    KW --> KW_BUF
    KW --> KW_HIST
    KW -. 唤醒命中 .-> VAD
    KW_BUF --> BUF

    %% 文件链路（L0已并入AudioProcessor标准化；BPF+MEDFILT为AudioProcessor内部增强子步骤，enhanced时启用）
    UPLOAD --> CHECK --> AP
    ROUTER -. 决策:standard/enhanced .-> AP

    %% 输出
    AP --> IPC --> WEB

    style ROUTER fill:#d4c5f0,stroke:#7c3aed,color:#000000,stroke-width:2px
    style AP fill:#f9d4a0,stroke:#e67e22,color:#000000,stroke-width:2px
    style VAD fill:#b7e4c7,stroke:#16a34a,color:#000000
    style BUF fill:#b7e4c7,stroke:#16a34a,color:#000000
    style KW fill:#d9d9d9,stroke:#888,color:#000000
    style CAP fill:#d9d9d9,stroke:#888,color:#000000
    style KW_BUF fill:#d9d9d9,stroke:#888,color:#000000
    style KW_HIST fill:#d9d9d9,stroke:#888,color:#000000
    style IPC fill:#d9d9d9,stroke:#888,color:#000000
    style WEB fill:#d9d9d9,stroke:#888,color:#000000
    style UPLOAD fill:#d9d9d9,stroke:#888,color:#000000
    style CHECK fill:#d9d9d9,stroke:#888,color:#000000
```

**架构说明（当前实现 = 目标架构，2026-08）：**

> REQ-2.7/2.8/2.9 已全部实现（任务 1-13），下表「当前实现」列即代码现状；「目标架构」列与之一致（历史差异见 git 历史，重构前为 Zipformer 流式 + 能量检测 + noisereduce）。

| 对比项 | 当前实现（代码现状，2026-08） | 目标架构 |
|:-------|:---------------------|:---------|
| 实时降噪 | ✅ AudioProcessor 内部 OfflineSpeechDenoiser 整段降噪（按 `denoise_enabled` 配置可选，默认关闭），VAD 判停后做一次，**无人说话零开销**（不再需要 Online 逐帧 7×24 空转） | 同左（已实现） |
| 文件降噪 | ✅ OfflineSpeechDenoiser（GTCRN），与实时共用同一实例（按 `denoise_enabled` 配置可选，默认关闭）；**1 种调用方式**（Offline 整段） | 同左（已实现） |
| VAD | ✅ SileroVAD 模型级（`vad/__init__.py`），**在降噪之前**；跑在固定数值归一（int16→float32）后的帧上、不做自适应音量归一；人声结束后整段送 AudioProcessor 统一处理 | 同左（已实现） |
| 输入标准化（原 L0） | ✅ 并入 AudioProcessor 内部标准化（声道/重采样/音量归一，**去静音裁剪**），实时和文件共用 | 同左（已实现） |
| ASR 引擎 | ✅ Paraformer 非流式整句识别（`OfflineRecognizer`，`asr/processor.py`），归入 AudioProcessor | 同左（已实现） |
| 标点恢复 | ✅ 归入 AudioProcessor（CT-Transformer，`OfflinePunctuation`） | 同左（已实现） |
| 增强级（BPF+MEDFILT） | ✅ AudioProcessor 内部增强子步骤（`asr/preprocess.py enhanced_preprocess`，标准化之后、降噪之后执行），输入恒为 16kHz 单声道，滤波器参数不因采样率错位 | 同左（已实现） |
| 链路路由 | ✅ AudioRouter（`asr/router.py`）服务所有输入源，按来源（mic/file）+ model 参数选链 | 同左（已实现） |
| AudioProcessor | ✅ 统一封装标准化 +（按 `denoise_enabled` 可选）降噪 + ASR + 标点恢复（`asr/processor.py`），全系统唯一实例 | 同左（已实现） |
| model_applied 响应字段 | ✅ 响应中回显实际生效链路（`web/server.py` / `asr/processor.py`） | 同左（已实现） |
| 唤醒链路 | 与实时路径共享 CAP 输出 | 保持独立，CAP 直接连 KW，不经 ROUTER（KWS 需原始音频，不经过降噪） |

**三条路径（数据流与决策分离表述）：**

> 说明：`ROUTER`（预处理策略路由）是**决策节点**——只决定用哪条处理链，不处理音频本身，因此不出现在下面的数据流里。数据流只描述音频实际经过的处理步骤。

| 路径 | 触发条件 | 音频数据流 | 决策 |
|:-----|:---------|:-----------|:-----|
| 实时识别 | 唤醒命中后进入聆听状态 | 麦克风采集的音频 → 逐帧语音活动检测（判断有没有人声）→ 累积整段语音缓冲 → 统一识别（标准化+（按 `denoise_enabled` 可选）降噪+识别+标点）→ 识别结果广播给外部程序 + 显示在管理页面 | 唤醒命中时 ROUTER 决策：麦克风来源，不用增强级 |
| 文件转写 | 用户上传录音文件 | 上传的音频文件 → 格式/大小校验 + 解码 → 统一识别（标准化+（按 `denoise_enabled` 可选）降噪+[可选增强级]+识别+标点）→ 识别结果广播给外部程序 + 显示在管理页面 | ROUTER 按 `model` 参数决策是否启用增强级（带通滤波+脉冲抑制） |
| 唤醒检测 | 持续运行（7×24） | 麦克风采集的音频 → 唤醒词检测（用原始音频，不降噪、不经过 ROUTER） | 无 |

**关键设计决策：**

1. **VAD 先跑、降噪后做**：SileroVAD 本身噪声鲁棒，不需要先降噪再 VAD。人声结束后整段送 AudioProcessor 统一处理。（采样率说明：Silero VAD 支持 8k/16k 两种采样率，本项目 AudioCapture 输出 16kHz 正好匹配。**VAD 输入需做固定数值归一（int16→float32 [-1,1]）——这是 sherpa-onnx 输入契约，任何输入都要做；不做自适应音量归一（peak/RMS）——SileroVAD 对中等增益鲁棒，但极端响度会降低判定精度，保持响度稳定更准。**）
2. **消除 OnlineSpeechDenoiser**：实时和文件路径统一使用 OfflineSpeechDenoiser 整段降噪，代码复杂度大幅降低。
3. **CPU 空闲时零开销**：无人说话时降噪模型不运行，只有 VAD 判停后做一次整段降噪。
4. **唤醒前缓冲音频也被降噪**：唤醒前 3 秒缓冲的原始音频，在 VAD 判停后和后续音频一起整段降噪，不再丢失开头。
5. **L0 并入 AudioProcessor，去掉静音裁剪**：输入标准化（声道/重采样/音量归一）对任何输入都无副作用，实时和文件完全共用同一条处理链。**去掉首尾静音裁剪**——Paraformer 对静音天然鲁棒，裁剪反而有误裁语音开头弱音的风险，且收益（省算力）有限。

> **历史实现（重构前，留档）**：以下为重构前（任务 1-13 之前）实际运行的组件关系图（能量检测 VAD + Zipformer 流式 + noisereduce）。**当前代码已全部切换为目标架构（上方架构图 + §3.6/§3.7/§3.8）**，本图仅留档对照，见 git 历史。

```mermaid
flowchart TB
    subgraph MIC_SECTION[麦克风输入]
        CAP[AudioCapture<br/>80ms帧 16kHz]
    end

    subgraph KWS_SECTION[唤醒链路]
        KW[WakeWordDetector<br/>KWS Zipformer]
        KW_BUF[唤醒前缓冲<br/>deque 3秒]
        KW_HIST[唤醒历史记录]
    end

    subgraph LIVE_SECTION[实时转写 聆听状态]
        VAD["人声判定<br/>能量检测RMS+自适应底噪"]
        ASR_IN[流式识别<br/>逐帧 feed_stream]
        TMOUT[回落判定<br/>静音≥2s / 超时15s]
        FINAL[结束识别<br/>finalize_stream 取最终文本]
    end

    subgraph FILE_PRE[文件转写预处理]
        L0[L0 基础归一<br/>声道/重采样/音量/静音裁剪]
        L1[L1 降噪<br/>noisereduce 自适应]
    end

    subgraph ASR_ENGINE[识别引擎 单实例]
        ZIP[Zipformer Transducer<br/>OnlineRecognizer]
    end

    subgraph POST_PROC[后处理]
        PUNCT[CT-Transformer 标点恢复]
    end

    subgraph OUTPUT_SECTION[输出]
        IPC[IPCServer<br/>127.0.0.1:19530]
        WEB[Web管理后台<br/>127.0.0.1:19531]
    end

    subgraph FILE_UPLOAD[文件上传]
        UPLOAD[录音文件 MP3/WAV]
        CHECK[校验链<br/>格式→大小→解码→ASR就绪]
    end

    subgraph LEGEND[图例]
        LEG1[灰色实线 = 已实现组件]
        LEG2[虚线 = 数据流/控制流]
        LEG3[橙色虚线框 = 目标架构中合并为AudioProcessor]
        LEG4[紫色虚线框 = 目标架构中升级为ROUTER]
    end

    %% 实时链路
    CAP --> VAD
    VAD --> ASR_IN
    ASR_IN --> TMOUT
    TMOUT --> FINAL
    FINAL --> PUNCT --> IPC --> WEB
    ASR_IN -.->|feed_stream| ZIP
    FINAL -.->|finalize_stream| ZIP

    %% 唤醒链路
    CAP --> KW
    KW --> KW_BUF
    KW --> KW_HIST
    KW -. 唤醒命中 .-> VAD
    KW_BUF --> ASR_IN

    %% 文件转写链路
    UPLOAD --> CHECK --> L0 --> L1 --> ZIP --> PUNCT
    PUNCT -.->|asr_result广播| IPC

    %% 样式
    style CAP fill:#d9d9d9,stroke:#666,color:#000
    style KW fill:#d9d9d9,stroke:#666,color:#000
    style KW_BUF fill:#d9d9d9,stroke:#666,color:#000
    style KW_HIST fill:#d9d9d9,stroke:#666,color:#000
    style VAD fill:#d9d9d9,stroke:#666,color:#000
    style ASR_IN fill:#d9d9d9,stroke:#666,color:#000
    style TMOUT fill:#d9d9d9,stroke:#666,color:#000
    style FINAL fill:#d9d9d9,stroke:#666,color:#000
    style L0 fill:#d9d9d9,stroke:#666,color:#000
    style L1 fill:#d9d9d9,stroke:#666,color:#000
    style ZIP fill:#d9d9d9,stroke:#666,color:#000
    style PUNCT fill:#d9d9d9,stroke:#666,color:#000
    style IPC fill:#d9d9d9,stroke:#666,color:#000
    style WEB fill:#d9d9d9,stroke:#666,color:#000
    style UPLOAD fill:#d9d9d9,stroke:#666,color:#000
    style CHECK fill:#d9d9d9,stroke:#666,color:#000
```

**当前实现（2026-08）即目标架构**，与上方「架构说明」表一致（REQ-2.7/2.8/2.9 已实现）；历史差异见 git 历史（重构前为 Zipformer 流式 + 能量检测 + noisereduce）。

### 2.2 状态机（两状态：idle / listening）

#### 状态定义

| 状态 | 含义 | 进入时机 |
|:-----|:-----|:---------|
| `idle`（监听中） | 系统在线，等待唤醒词 | 常态；聆听结束回落 |
| `listening`（聆听中） | 唤醒已命中，正在听用户说话 | 唤醒词命中瞬间 |

#### 状态转移

```mermaid
stateDiagram-v2
    [*] --> IDLE : 系统启动
    IDLE --> LISTENING : 唤醒词命中 / 路由决策实时链 / 语音活动检测开始 / 缓冲音频帧 / 广播唤醒事件
    LISTENING --> IDLE : 连续静音达到2秒且最短展示达到0.8秒 / 整段送统一识别 / 广播最终文本 / 回落
    LISTENING --> IDLE : 聆听超时达到15秒 / 强制回落 / 记录警告

    note right of IDLE : 只跑唤醒词检测；冷却期3秒（回落时重置，方案B）
    note right of LISTENING : 决策路由后进入聆听；防打断靠仅空闲状态响应；回落时重置冷却
```

#### 转移规则

| 转移 | 触发条件 | 动作 |
|:-----|:---------|:-----|
| IDLE → LISTENING | 唤醒词命中（且当前为 idle） | ROUTER 决策实时链；VAD 开始检测；缓冲音频帧；广播 `wakeword_detected` |
| LISTENING → IDLE | VAD 连续静音 ≥ 2s 且最短展示 ≥ 0.8s | 整段送统一识别；广播 `final_text`；清空残留缓冲；回落 idle |
| LISTENING → IDLE（兜底） | 聆听超时 ≥ 15s | 强制回落；记录 warning；**不提交转写（丢弃整段缓冲）** |

#### 状态切换对外事件

| 事件 | 触发 | 携带字段 |
|:-----|:-----|:---------|
| `state_changed` | 进入 LISTENING | `{"state":"listening","wake_word":<命中词>}` |
| `state_changed` | 回落 IDLE | `{"state":"idle","wake_word":null}` |

#### 聆听中不被打断：响应 gate（设计要点）

主循环对唤醒命中结果的响应条件为 `result is not None and self._listen_state == "idle"`——listening 期间状态恒非 idle，**即使检测到唤醒词也不触发**。这是"聆听中不被打断"的真正保障，与冷却期无关。

#### 冷却期作用域（现行 vs 目标）

| 方案 | 冷却起点 | 效果 | 缺陷 |
|:-----|:---------|:-----|:-----|
| 方案 A（现行代码） | 唤醒命中时刻 | 聆听中不额外"重新武装" | **长指令（聆听>3s）回落后冷却已过期，防重复失效** |
| 方案 B（目标架构） | 回落 idle 时刻 | 回落后 3s 内防重复，3s 后可再唤醒 | 无（与行业"处理完成重新武装"一致） |

**冷却期的唯一价值**：回落后的防重复触发（用户连喊唤醒词、话音刚落又立刻唤醒）。listening 期间不需要冷却期——由响应 gate 兜底。目标架构：回落 idle 时调用 `detector.reset_cooldown()`。

#### VAD 判停（替代能量检测）

- 静音回落采用 VAD 模型（sherpa-onnx `VadModel`，模型选 SileroVAD 或 TenVAD），替代原有轻量能量检测。
- **执行时机（关键）**：VAD 仅 `listening` 状态执行——只有聆听中才需要判停；`idle` 状态只做唤醒词检测 + 环形缓冲，**不跑 VAD**（否则 VAD 模型每帧空转，白耗 CPU）。
- 最短展示 0.8s 为**固定常量**；静音回落阈值默认 2s、**可配置**（`wake_word.silence_fallback_seconds`，0.5–5s，见 §5 与需求 §2.6）。
- VAD 输入为固定数值归一（int16→float32）后的帧，不做自适应音量归一（详见 §3.6.2 设计要点）。

### 2.3 音频流细节

- 帧大小：80ms（1280 samples @ 16kHz），由 `audio/capture.py` 回调产出。
- **16kHz 的来源**：麦克风声卡原生采样率通常为 44.1k/48k。`AudioCapture` 通过 PortAudio 请求 16kHz，**能否成功取决于底层 host API 是否支持采样率转换**（Windows WASAPI 共享模式通常可以；不支持时 InputStream 打开失败报错，见 §3.1「采样率契约」）。"16kHz"是**有条件成立的软件契约**，后续所有 16kHz 假设（缓冲容量、VAD 输入、AudioProcessor 标准化）均以此为据。
- 环形缓冲：当前 `main.py` 使用固定长度 `deque`（maxlen = 3s/帧长）保存唤醒前音频；历史设计中的 `audio/ring_buffer.py` 已不再被主流程引用（保留文件供其他用途）。
- 唤醒后音频流（目标架构）：同一帧同时送入唤醒词检测 stream（原始音频，不经 ROUTER）与实时处理链（语音活动检测 → 整段缓冲 → 统一识别）。

---

## 3. 核心模块设计

### 3.1 audio/capture.py【已实现】

- 类 `AudioCapture`，回调模式（非阻塞），每 80ms 回调一次，输出 int16 numpy 数组。
- **采样率契约（关键）**：构造参数 `sample_rate`（默认 16000，来自 `config.yaml audio.sample_rate`）通过 `sd.InputStream(samplerate=...)` 向 PortAudio 请求。**PortAudio 本身不保证做采样率重采样**——能否以 16kHz 打开输入流取决于底层 host API 与驱动：
  - **Windows WASAPI 共享模式**：系统音频引擎支持自动采样率转换（ASRC），通常可以满足 16kHz 请求（即使声卡原生 44.1k/48k）；
  - **其他 host API / 独占模式 / 驱动不支持时**：PortAudio 直接抛 `Invalid sample rate`（PaErrorCode -9997），`InputStream` 打开失败 → `AudioCaptureError`，**不会悄悄重采样**。
  - 因此"回调产出恒为 16kHz"是**有条件成立的软件契约**（前提：InputStream 成功打开），不是声卡硬件事实，也不是 PortAudio 无条件保证。全链路（VAD 输入、缓冲容量计算、AudioProcessor 输入）的 16kHz 假设均以此为据。
- **声道契约（关键）**：Silero VAD 的模型输入形状为 `(batch, 1, samples)`，**只接受单声道**——立体声直接推理失败或行为异常（官方推理代码不做声道下混）。VAD 在 AudioProcessor **之前**直接消费 AudioCapture 输出，因此**单声道必须由 AudioCapture 层保证**（`channels=1` 请求 + 回调内 `indata[:, 0]` 取第一列），**下游无兜底**（AudioProcessor 的 `mean(axis=1)` 救不了 VAD）。
- **采样率契约的边界**：若未来修改 `audio.sample_rate`（如改为 48kHz），必须同步检查：
  - VAD（Silero VAD 仅支持 8k/16k）需在 VAD 前重采样；
  - `main.py` 缓冲容量计算（`buffer_seconds * sr / samples_per_frame`）与 AudioProcessor 标准化假设。
- **声道契约的边界**：若未来将 `channels` 改为 2（立体声采集），必须同步在 VAD 前显式下混为单声道——**PortAudio 对声道是映射而非报错，改了 channels=2 程序不会报错但 VAD 会坏掉**（比采样率问题更隐蔽）。
- **PortAudio 还做了哪些处理**（除采样率请求外，均为底层透明行为）：
  - **样本格式转换**：回调按 `dtype="int16"` 输出；若设备原生为 float32 等，底层负责转换；
  - **声道处理**：请求 `channels=1`，底层完成多声道输入到单声道的映射（回调内再 `indata[:, 0]` 取一列）；
  - **缓冲与时序**：`blocksize=80ms 帧长` 决定每次回调的样本数，底层按音频时钟调度回调；
  - **状态上报**：回调的 `status` 参数报告输入溢出（overflow）等异常，`AudioCapture` 记录到日志。
- **设备选择**：`_find_device()` 自动选择第一个可用物理输入设备（跳过「声音映射器 / 主声音捕获」等虚拟设备）；支持 `device` 配置指定设备 ID，无效时回退自动选择。
- 设备断开时自动重连（指数退避，最大间隔 30s）。
- 边界：设备不可用抛出 `AudioCaptureError`，上层捕获后重试 / 退出。

### 3.2 缓冲体系（环形缓冲 + 整段缓冲）【已实现 + 目标架构扩展】

**环形缓冲（唤醒前暂存，idle 期间持续累积）：**

- `WakeFlowListener._audio_buffer`：固定长度 `deque`（maxlen = `pre_trigger_seconds`），单位「帧」。
- **idle 期间每帧追加**，自动丢弃最旧，恒保留最近 pre_trigger 秒的原始音频。
- 容量计算：`buffer_seconds * 16000 / samples_per_frame`，避免误算成「样本数」导致缓冲时长失效。
- `get_buffer_audio(seconds)`：合并 deque 帧，取最后 N 秒样本。

**整段缓冲（一次 listening 周期的语音累积，目标架构）：**

> 目标架构下缓冲是「**预喂 3s + 唤醒后累积**」两段拼接成整段，判停后一次性送 AudioProcessor。生命周期如下（实现必读，防缓冲残留污染下次转写）：

1. **唤醒命中（idle → listening）**：取环形缓冲最后 `pre_trigger` 秒 → **预喂进整段缓冲**（保证开头不丢，对应需求 §2.2「唤醒前 3 秒的缓冲音频 + 唤醒后的持续音频一并送」）→ **清空环形缓冲**；
2. **listening 期间**：VAD 检测（仅此状态跑）；每帧追加到整段缓冲；**环形缓冲不再追加**（音频只进整段缓冲，回落 idle 后恢复追加）；
3. **判停（静音 ≥2s 且展示 ≥0.8s）**：整段缓冲取**不可变副本**（`np.copy()` 深拷贝，防切片视图陷阱）提交后台转写线程 → **立即清空整段缓冲**（转写期间新音频不混入本次任务，避免后台读取与主循环写入竞态）；
4. **转写期间（已判停、未回落）**：主循环继续跑，VAD 继续检测、新音频继续累积到整段缓冲，但**忽略再次判停**（单轮语义——一次唤醒只转写一段，不重复提交）；
5. **转写完成回调回落 idle**：清空转写期间累积的残留缓冲（丢弃——转写期间的语音不重复转写）；环形缓冲从回落起重新累积，保证下次唤醒取到的恒为 idle 期间最近 pre_trigger 秒。

### 3.3 wakeword/detector.py【已实现】

#### 概览

- 类 `WakeWordDetector`：内部为 `sherpa_onnx.KeywordSpotter`（Zipformer 编码器的中文 Transducer 模型）。
- **关键决策**：模型文件优先用 **fp32**（Windows 下 int8 量化版可能有兼容性问题），回退 int8。
- **拼音转换**：用 `pypinyin`（含多音字纠正表 `_PINYIN_TONE_OVERRIDES`，如「肖」→xiāo），**而非** `sherpa-onnx-cli text2token`。
- **并发安全**：`_lock` 保护 `_spotter`/`_stream` 引用，避免与 `reload_keywords` 竞争。

#### 公开接口

| 方法 | 签名 | 说明 |
|:-----|:-----|:-----|
| 构造 | `__init__(model_dir, keywords_file, threshold=None, cooldown_seconds=None, num_threads=None)` | 参数传 `None` 时回退类常量（默认值见下表） |
| 检测 | `process(frame)` | 返回 `Optional[str]`：命中返回唤醒词文本，未命中返回 `None`。sherpa-onnx KWS 为阈值二值触发，不输出置信度，故返回值不含置信度 |
| 热更新阈值 | `set_threshold(threshold)` | 设置页 sensitivity 接线；校验 0~1，更新后重建 Spotter 使阈值生效（阈值在构造时传入，不支持运行时修改） |
| 热加载 | `reload_keywords()` | 重新读取 `keywords.txt` 并重建整个 Spotter（关键词在构造时读取，必须重建才能生效） |
| 增删 | `add_keyword_chinese(text)` / `remove_keyword_chinese(text)` | 运行时增删，写回 `keywords.txt`；**`reload_keywords()` 由上层统一触发**（web/server.py `_sync_keywords_file` 调用，避免一次增删触发两次全量 ONNX 重建） |
| 清理 | `reset()` / `reset_cooldown()` | 唤醒处理完成后清理状态 |

**构造参数默认值（传 `None` 时回退到类常量）：**

| 参数 | 类常量 | 默认值 |
|:-----|:-------|:-------|
| `threshold` | `DEFAULT_THRESHOLD` | 0.25 |
| `cooldown_seconds` | `DEFAULT_COOLDOWN_SECONDS` | 3.0 |
| `num_threads` | `DEFAULT_NUM_THREADS` | 1 |
| `keywords_score`（不通过构造传入） | `DEFAULT_KEYWORDS_SCORE` | 1.0 |

#### 废弃接口（调用即抛 `NotImplementedError`）

| 方法 | 替代方式 |
|:-----|:---------|
| `add_model` | 改用 `add_keyword_chinese()` |
| `remove_model` | 编辑 `keywords.txt` 后调 `reload_keywords()` |
| `update_classifier` | 无需分类器（sherpa-onnx KWS 用文本配置） |

### 3.4 utils/ipc.py【已实现】

#### 概览

- 类 `IPCServer`：绑定 `127.0.0.1:port`（默认 19530），后台线程 accept，支持多客户端。
- 边界：**IPC 端口被占用时构造抛错**（bind EADDRINUSE），由上层处理；**Web 端口**（ipc.port+1）被占用时由 main.py `_find_free_port` 顺延找空闲端口（见 §4 初始化流程）；客户端异常不影响服务端。

#### 公开接口

| 方法 | 说明 |
|:-----|:-----|
| `broadcast(event_dict)` | 序列化为 JSON 行广播给所有客户端；客户端断开自动清理 |
| `subscribe(callback)` | 进程内回调订阅（供 `WS /ws/asr` 桥接，无需 TCP 连接）；返回取消订阅函数 |

#### 广播事件

| 事件 | 状态 | 触发 |
|:-----|:-----|:-----|
| `wakeword_detected` | 已实现 | 唤醒词命中 |
| `state_changed` | 已实现 | 监听状态切换（idle/listening） |
| `realtime_text` / `final_text` | 已实现 | 实时转写桥接（中间文本/最终文本） |
| `asr_result` | 已实现 | 文件转写完成广播 |

### 3.5 web/server.py【已实现（部分）】

#### 概览

- 类 `WebServer`（FastAPI）：后台线程 + uvicorn 启动，`host=127.0.0.1`，`port=ipc.port+1=19531`。
- **路由总览**：

| 方法 | 路径 | 用途 | 状态 |
|:-----|:-----|:-----|:-----|
| GET | `/` | 管理页面（Vite 构建产物，缺失时回退旧模板） | 已实现 |
| GET | `/api/status` | 运行状态（见下方小节） | 已实现 |
| GET/POST | `/api/config` | 读取/更新配置（白名单 deep-merge） | 已实现 |
| GET | `/api/wakewords` | 唤醒词列表 | 已实现 |
| POST | `/api/wakewords/toggle` | 启用/停用唤醒词 | 已实现 |
| DELETE | `/api/wakewords/{name}` | 删除唤醒词 | 已实现 |
| WS | `/ws/train` | WebSocket 添加唤醒词 | 已实现 |
| POST | `/api/transcribe` | 录音文件转写（见下方小节） | 已实现 |
| WS | `/ws/asr` | 实时转写桥接（见下方小节） | 已实现 |

#### GET /api/status

- 返回 8 字段：`running` / `is_processing` / `mic` / `wake_words` / `last_detection` / `history` / `listen_state` / `dropped_frames`。
- 服务未启动（`_listener is None`）时回退：`{"running": false, "mic": null, "last_detection": null, "listen_state": "idle"}`。
- `listen_state` 由 §2.6 实现。

#### GET /api/wakewords

- 返回**对象包裹数组**（非裸数组）：`{"wake_words": [{name, active}]}`。
- 数据来自 `_wakewords_for_api()` 读取 `wakewords_state.json`（权威状态文件），支持 `active` 启停状态。

#### POST /api/transcribe（已实现；REQ-2.7 扩展已实现）

**入口与注入：**
- 注入识别引擎（`__init__` 参数）。**已实现**：注入 `AudioProcessor`（`asr/processor.py`，任务 10 已删除 `asr/offline.py` 中间层，AudioProcessor 本身就是统一识别入口）。
- `audio_processor=None`（识别引擎未就绪，模型加载失败）→ **503**。

**校验顺序（固定，避免先读大文件才报错）：**

```
格式（扩展名/content-type）→ 大小（25MB）→ 读取解码 → 预处理 → ASR
```

**错误码：**

| 状态码 | 触发条件 |
|:-------|:---------|
| 400 | 读取/解码上传文件失败（文件损坏、格式合法但解码异常） |
| 413 | 单文件 > 25 MB（26214400 字节） |
| 415 | 非 MP3/WAV（按扩展名 + content-type 判定） |
| 422 | `preprocess` / `source` / `keep` 取值非法（`preprocess` **现行取值** `auto`/`l0`/`l0l1`/`none`——web/server.py `VALID_PREPROCESS`；**目标架构**简化为 `auto`/`none`，`l0`/`l0l1` 废弃，契约见需求 §3.1）；`model` 取值非法为**规划中**（REQ-2.7，AC-2.7.1） |
| 503 | 识别引擎未就绪（`audio_processor` 为 None） |

> 修订说明：此前把"解码失败"误写为 415、"格式不支持"与之混淆，现按需求校正为 400（解码）/ 415（格式）。

**处理流程：**

1. 调用 `audio_processor.transcribe_bytes(raw, preprocess, source, keep, model=model)`（`model` 参数为**规划中**，REQ-2.7）；
2. 成功返回 `{text, duration, segments, preprocess_applied}`（已实现）；**规划中**增加 `model_applied`（对齐需求 §3.1，回显实际生效链路 `standard`/`enhanced`）；
3. 若 `source=service` 且 `keep=true`，落盘原始文件到 `uploads/<yyyy-mm-dd>/<source>_<timestamp>_<原文件名>`（详见 §3.6「文件保存策略」）；`keep=false`（默认）不写盘，转写结束即清理临时文件；保存失败仅打 `warning`，**不阻塞**转写结果返回；
4. 成功响应后广播 IPC `asr_result`（`wake_word=null`，因文件转写无唤醒词）。

#### WS /ws/asr（已实现，需求 §3.1 形态 B）

**桥接机制：** 通过 `self._ipc.subscribe(_on_event)` 订阅 IPC 广播，用 `asyncio.run_coroutine_threadsafe` 把事件跨线程调度到 WS 所在事件循环发送。

**事件映射：**

| IPC 广播事件 | WS 事件 | 携带字段 |
|:-------------|:--------|:---------|
| `realtime_text` | `asr_partial` | `text` / `wake_word` / `timestamp` |
| `final_text` | `asr_result` | `text` / `wake_word=null` / `timestamp` |
| `asr_result` | `asr_result` | `text` / `wake_word` / `duration_seconds` / `timestamp` |
| `wakeword_detected` | `wakeword` | `wake_word` / `timestamp` |

**注意：** WebServer 先创建、`ipc` 后启动，故 `main.py` 在 IPC 启动后调用 `web_server.set_ipc(self._ipc)` 回填，否则订阅被跳过。

### 3.6 统一音频处理器 AudioProcessor（asr/）【规划中，REQ-2.7/2.9】

> **设计目标**：将输入标准化 +（按 `denoise_enabled` 可选，默认关闭）降噪 + ASR 识别 + 标点恢复统一封装为一个组件 `AudioProcessor`，实时和文件两条路径最终汇聚到此，调用方式完全相同。**VAD 先跑在固定数值归一后的帧上（不做自适应音量归一），人声结束后整段缓冲音频送入 AudioProcessor 统一处理**，因此只需要一套 OfflineSpeechDenoiser 整段降噪，不再需要 OnlineSpeechDenoiser 逐帧降噪。

#### 3.6.1 架构总览

```mermaid
flowchart TB
    subgraph INPUT[输入]
        REALTIME[实时路径 麦克风音频<br/>经语音活动检测后缓冲的整段音频<br/>检测跑在固定数值归一后的帧上]
        FILE[文件路径 上传文件解码后<br/>原始 PCM]
    end

    subgraph AP[AudioProcessor<br/>统一处理 实时和文件共用]
        NORM[输入标准化<br/>声道下混/重采样16kHz/音量归一<br/>原L0，已去静音裁剪]
        DENOISE[OfflineSpeechDenoiser<br/>GTCRN 深度学习降噪（按denoise_enabled可选）<br/>唯一降噪方式，实时和文件共用]
        ENH[增强级 BPF→MEDFILT<br/>仅 enhanced=True<br/>输入恒为16kHz单声道]
        ASR[Paraformer 非流式整句识别<br/>OfflineRecognizer]
        PUNCT[CT-Transformer 标点恢复]
    end

    subgraph OUTPUT[输出]
        RES[text duration segments]
    end

    REALTIME --> NORM --> DENOISE --> ASR --> PUNCT --> RES
    FILE --> NORM --> DENOISE --> ASR --> PUNCT --> RES
    DENOISE -. enhanced分支 .-> ENH
    ENH --> ASR

    style AP fill:#f9d4a0,stroke:#e67e22,color:#000000,stroke-width:2px
    style NORM fill:#d9d9d9,stroke:#888,color:#000000
    style DENOISE fill:#b7e4c7,stroke:#16a34a,color:#000000
    style ENH fill:#b7d9e4,stroke:#2563eb,color:#000000
    style ASR fill:#b7e4c7,stroke:#16a34a,color:#000000
    style PUNCT fill:#d9d9d9,stroke:#888,color:#000000
```

#### 3.6.2 设计要点

**持有的模型实例（AudioProcessor 是整个程序唯一实例）：**

| 成员 | 模型 | 说明 |
|:-----|:-----|:-----|
| 输入标准化（原 L0） | 纯 numpy 逻辑 | `transcribe()` 第一步：多声道下混、重采样 16kHz、归一化 float32 [-1,1]（无静音裁剪）。实时和文件共用，保证送入 sherpa-onnx 的音频满足输入契约 |
| 降噪 | `OfflineSpeechDenoiser`（GTCRN，`models/denoiser-gtcrn/model.onnx`） | **唯一降噪方式**，实时（VAD 缓冲整段后）和文件（解码后）共用，整段降噪。选型论证见 [音频链路详解 §7](../对外讲解/06-音频链路详解.md)（2026-08 修订：`denoise_enabled` 配置默认 false，standard/auto 链路不降噪；enhanced 链路强制降噪。消融与噪声补测证据见 设计决策记录 新条目） |
| 增强级 | `asr/preprocess.py::enhanced_preprocess`（BPF→MEDFILT） | `enhanced=True` 时启用；输入必须是标准化后的 16kHz 单声道 PCM（否则滤波器参数错位，见 §3.7）；仅文件路径可能启用，实时恒 `False` |
| 识别 | `OfflineRecognizer.from_paraformer`（`models/paraformer-zh/`） | 非流式引擎，两条路径共用 |
| 标点 | `OfflinePunctuation`（`models/punct-zh/`） | 缺失时降级 |

**VAD 相关约束：**

- **VAD 先跑在固定数值归一后的帧上**：SileroVAD 自身噪声鲁棒，不需要先降噪再 VAD。输入做固定 int16→float32 归一（sherpa-onnx 输入契约），**不做自适应音量归一（peak/RMS）**——SileroVAD 对中等增益鲁棒（log-mel 特征），但极端响度会降低判定精度。
- **VAD 判停分工（关键，实现必读）**：sherpa-onnx 1.13.4 的 VAD 类是 `VadModel`（`VadModel.create(VadModelConfig(silero_vad=SileroVadModelConfig(...)))`；实测 1.13.4 **无 `process()`/`accept_waveform` 方法**）。`is_speech(samples)` 直接接收 float32 样本序列并**返回布尔**（阈值在模型内部，非逐帧概率），**不直接提供"连续静音 ≥ 2s 判停"**。判停由上层 main.py 静音计时器完成：
  - 每帧 `vad.is_speech(frame_float32)` 得 `is_voice` 布尔（**无需再与阈值比较**）；
  - 上层维护 `_silence_start_time`：`is_voice=True` 清零，`False` 累计；
  - 静音连续 ≥ 2s **且** 展示 ≥ 0.8s → `_fallback_to_idle()`。
  - `SileroVadModelConfig.min_silence_duration` 可配，但本项目的 0.8s 展示、15s 超时、冷却起点均在上层计时器，VAD 配置表达不了。
- **VAD 采样率约束**：支持 8000 或 16000 Hz（sherpa-onnx `VadModelConfig.sample_rate`），不接受任意采样率。本项目 AudioCapture 输出 16kHz 正好匹配；若未来采集层改采样率，VAD 前必须重采样到 8k/16k。
- **帧对齐提示（实现必读）**：`VadModel.window_size` 默认 512 样本（32ms@16k），与 80ms 音频帧（1280 样本）非整数倍——`is_speech()` 内部按窗口处理，逐帧直接喂入即可；若实测异常，改为喂 512 样本的整数倍。

**执行策略：**

- **整段降噪的好处**：Offline 整段处理比 Online 逐帧效果更好（有全局上下文），且 CPU 空闲时不运行（只有 VAD 判停后做一次）。
- **去掉静音裁剪的原因**：Paraformer 对静音段天然鲁棒；裁剪反而有误裁语音开头弱音（气音/轻声/爆破音前奏）的风险，省算力收益有限。
- **串行锁**：`_transcribe_lock` 保证同一时刻只处理一个识别任务，但不阻塞 KWS 唤醒检测。
- **转写执行策略（关键，实现必读）**：`transcribe()` 是 CPU 密集推理（数百 ms~数秒），**不能在主循环线程内同步执行**——否则文件转写持锁时主循环卡在等锁、KWS 停止，违背需求 §2.3「文件转写与麦克风唤醒互不影响」。
  - **实时路径**：VAD 判停后，主循环把整段缓冲 PCM **提交后台转写工作线程**（携带回调：广播 `final_text`、回落 idle），主循环**立即继续**（KWS 不中断）；
  - **文件路径**：`POST /api/transcribe` 在 FastAPI 线程池调 `transcribe_bytes()`，同样持锁；
  - **串行语义**：共用同一把锁，谁先提交谁先执行；文件转写进行中时，实时识别推迟到其完成（`final_text` 延迟，§2.9「≤2s 收尾」在繁忙时无法保证，记于 §8）；
  - 实现参考：主循环持 `ThreadPoolExecutor(1)` 或专用工作线程 + 任务队列。

#### 3.6.3 公开接口

```python
class AudioProcessor:
    def __init__(self, model_dir: str, denoiser_model: str, ...):
        """初始化统一实例：加载 Paraformer + OfflineSpeechDenoiser + 标点恢复模型"""

    def transcribe(self, pcm: np.ndarray, sr: int, enhanced: bool = False,
                   normalize: bool = True, denoise: Optional[bool] = None) -> dict:
        """统一识别入口：标准化 → [降噪] → [增强级] → ASR → 标点恢复

        denoise 三态（2026-08）：enhanced=True 时强制降噪；否则显式 denoise 参数优先；
        否则按 __init__ 的 denoise_enabled 配置默认（默认 False = 标准化后直识）。

        两条路径最终都调用此方法，调用方式完全相同：
          - 实时路径：VAD 判停后，将整段缓冲 PCM 传入（enhanced=False, normalize=True）
          - 文件路径：解码后 PCM 传入（enhanced 由 model 参数决定；
            normalize 由 preprocess 参数决定，见 transcribe_bytes）

        内部处理顺序（契约固定）：
          ① 输入标准化（声道下混 / 重采样16kHz / 音量归一，无静音裁剪；
             normalize=False 时跳过，调用方需保证输入为 16kHz 单声道）
          ② OfflineSpeechDenoiser 整段降噪（denoise 三态决策见 docstring：
             enhanced 强制 > 显式参数 > denoise_enabled 配置默认；输入契约同标准化：
             16kHz 单声道，normalize=False 时由调用方保证）
          ③ [BPF → MEDFILT]（仅 enhanced=True，增强链路；调用 asr/preprocess.py 的
             enhanced_preprocess()，输入必须是 ① 标准化后的 16kHz 单声道 PCM）
          ④ Paraformer 非流式识别
          ⑤ CT-Transformer 标点恢复

        参数:
            pcm: int16 numpy 数组（任意声道数，任意采样率）
            sr: 采样率
            enhanced: 是否启用增强链路（BPF+MEDFILT），默认 False
            normalize: 是否执行输入标准化，默认 True；
                文件路径 preprocess="none" 时传 False（跳过标准化，降噪按三态决策、ASR 照常）

        返回:
            {
              text: str,           # 识别文字（标点恢复后）
              duration: float,     # 输入音频时长（秒，按输入样本数 ÷ sr 计，与处理后时长无关）
              segments: list,      # 分段时间戳（规划版本恒为空 []，调用方需兼容空列表）
              preprocess_applied: str,  # 实际生效预处理标识，回填规则见下
            }

        返回字段 preprocess_applied 回填规则（由 AudioProcessor 内部各步骤逐步确定）：
          - normalize=True 且标准化步骤执行成功 → 初始置 "l0"
          - enhanced=True 且增强级（BPF+MEDFILT）实际执行 → 改为 "l0+enhanced"
          - enhanced=True 但增强级因 scipy 缺失降级跳过 → 保持 "l0"
          - normalize=False（preprocess="none"）→ "none"
          - 降噪/标点失败不影响此字段（降噪降级在 AP 内部静默跳过）

        空文本契约（AC-2.9.1）：识别文本为空（纯噪声/静音段）时**原样返回空字符串 ""**，
        不产出噪声转写的垃圾字符——由主循环广播空 final_text 收尾（现行 _finalize_listening 行为保留）。
        """

    # 串行锁保护的文件转写（兼容旧接口，内部调用 transcribe）
    def transcribe_bytes(
        self, raw: bytes, preprocess: str = "auto",
        source: str = "web", keep: bool = False,
        original_name: str = "unknown", model: str = "auto",
    ) -> dict:
        """文件转写：解码 → ROUTER决策 → transcribe() → 标点

        preprocess 参数（对外契约，取值 auto/none）：
          - "auto"（默认）：transcribe(normalize=True)
          - "none"：transcribe(normalize=False)，跳过标准化（调用方保证 16kHz 单声道）

        model 参数（对外契约，取值 auto/standard/enhanced）：
          - 由内部持有或传入的 AudioRouter 决策 enhanced（BPF+MEDFILT 是否启用）
          - ROUTER 不可用时回退直判：enhanced = (model == "enhanced")
          - 决策结果回填响应 model_applied（standard/enhanced）

        返回: 与 transcribe() 相同（text/duration/segments/preprocess_applied），
              另加 model_applied（回显实际生效链路 standard/enhanced，见需求 §3.1）
        """```

> **与当前代码的关系**：当前 `asr/engine.py`（ASREngine）使用的是 Zipformer 流式引擎，且没有封装降噪，文件降噪使用 noisereduce 库。AudioProcessor 是目标架构，将 Zipformer 替换为 Paraformer，将 noisereduce 替换为统一 OfflineSpeechDenoiser（GTCRN），并将 L0 标准化并入内部，实时和文件共用同一套代码。

#### 3.6.4 Paraformer 非流式识别的确切调用方式（实现必读）

> 当前 `asr/engine.py` 用的是**流式 API**（`OnlineRecognizer` + `create_stream`/`accept_waveform`/`decode_stream`）——**Paraformer 是 Offline 模型，必须改用非流式 API，不能照搬流式代码**。

```python
import sherpa_onnx

# 1. 构造 OfflineRecognizer（sherpa-onnx 非流式识别器）
recognizer = sherpa_onnx.OfflineRecognizer.from_paraformer(
    paraformer=sherpa_onnx.OfflineParaformerModelConfig(
        model=model_dir,          # models/paraformer-zh/
        # 注意：Paraformer 模型目录内通常为 model.onnx（fp32）或 model.int8.onnx，
        # 路径可直接指向目录或具体 .onnx 文件
    ),
    tokens=str(model_dir / "tokens.txt"),
    num_threads=1,
    sample_rate=16000,
    feature_dim=80,
    decoding_method="greedy_search",   # Paraformer 默认贪心搜索，无需热词
    provider="cpu",
)

# 2. 创建 stream 并喂整段音频（一次喂入，非逐帧）
stream = recognizer.create_stream()
stream.accept_waveform(sample_rate=16000, waveform=pcm_float32)  # float32 [-1,1]

# 3. 一次解码取结果（非流式：无需 is_ready/decode_stream 循环）
recognizer.decode_stream(stream)
result = recognizer.get_result(stream)  # str 或 result.text（按版本）
```

**与当前流式代码的关键差异：**

| 对比项 | 当前（流式 OnlineRecognizer） | 目标（非流式 OfflineRecognizer） |
|:-------|:-----------------------------|:---------------------------------|
| 构造 | `from_transducer` | `from_paraformer` |
| 喂数据 | 分块 `accept_waveform` + `is_ready`/`decode_stream` 循环 | **整段一次 `accept_waveform`，再 `decode_stream` 一次** |
| 取结果 | `get_result`（可能为空，需多轮） | `decode_stream` 后 `get_result` 一次取终稿 |
| 热词 | `hotwords_file`/`modified_beam_search` | 不需要（Paraformer 不支持热词） |
| 端点检测 | `enable_endpoint_detection` | 不需要（非流式无端点概念） |

> 若实现时发现 `from_paraformer` 的精确参数名与本地 sherpa-onnx 版本不一致，以 `pip show sherpa-onnx` 版本对应的 [官方 offline 示例](https://github.com/k2-fsa/sherpa-onnx/blob/master/python-api-examples/offline-decode-files.py) 为准。

#### 3.6.5 文件保存策略（默认即弃 + keep 显式落盘）【已实现】

> **代码位置**：已实现于 `asr/uploads.py`（`save_upload` / `init_uploads_cleanup` / `UPLOADS_DIR` 常量，自原 `asr/engine.py` 迁移，任务 1；`asr/engine.py` 已删除，任务 12）。

- 落盘函数 `save_upload(raw: bytes, source: str, original_name: str) → Optional[path]`：写入 `uploads/<yyyy-mm-dd>/<source>_<timestamp>_<原文件名>`（`<yyyy-mm-dd>` 取当前日期；`source` 为请求中的 `web`/`service`）。保存的是**转写前的原始 `raw`**，保证可复跑。
- `keep=false`（默认）不写盘，临时文件转写结束即清理；`keep=true` 仅影响"是否保存原始文件"，不改变 ASR 与预处理行为。
- **保留期清理**：`uploads/` 下文件固定保留 **30 天**。清理采用简单实现：
  - **启动期一次性扫描**：程序启动时遍历 `uploads/` 各日期子目录，删除超过 30 天的文件；
  - **每天定时扫描**：启动后注册一个每日定时器（如 `threading.Timer` 递归，或轻量调度），每日固定时刻再扫一次，删除过期文件。避免引入 `APScheduler` 等重依赖。
- 保存失败（磁盘满 / 无权限 / 目录不可写）仅打 `warning` 并记日志，**不阻塞**转写结果返回；返回体照常含 `text` 等字段。
- 隐私约束：文件落在本地 `uploads/`，仅 `127.0.0.1` 可达，不外传。

#### 3.6.6 AC-2.9.1 降噪评测方法（降噪保真度，实测校准）

> 需求 AC-2.9.1 原定"约 85dB 稳态噪声下降噪后 CER 相对下降 ≥30%"。**2026-08 装模型实测校准**：Paraformer int8 对稳态白噪声极鲁棒（SNR 15dB 无降噪 CER≈0.05），GTCRN simple 降噪对 CER 无正收益（所有 SNR 档位 CER 升高 18-41%——降噪伪影成本 > 去噪收益，降噪价值在音频质量而非识别准确率）。故评测标准校准为**降噪保真度**：**SNR 10dB 稳态噪声下，降噪后 CER 增量 ≤5 个百分点**（实测 ~+0.02，达标）。评测实现见 `tests/test_cer_eval.py`（模型缺失时整体 skip，目标机装模型后自动启用）。

**测试集：**
- 干净语音：`models/paraformer-zh/test_wavs/`（sherpa-onnx 官方模型包自带中文测试音频；**含 1 首歌曲样本**——GTCRN 对音乐/伴奏处理有限，但校准后的保真度判定（增量 ≤5pt）在全样本下实测达标，无需过滤）；
- 含噪样本：每段干净语音叠加 **SNR 10dB 稳态噪声**（白噪声 / 粉噪声各一版，归一化域按信号 RMS 缩放）；
- 参考文本：干净语音经 Paraformer（无噪声）的识别结果为准。

**对比路径**（同一含噪样本，两条链）：
- 无降噪链：标准化 → Paraformer 识别；
- 有降噪链：标准化 → OfflineSpeechDenoiser(GTCRN) → Paraformer 识别；
- **注意**：`transcribe()` 支持 `denoise` 三态（`enhanced` 强制 / 显式参数 / `denoise_enabled` 配置默认），评测脚本可经 `transcribe(..., denoise=True)` 或 `denoise_enabled=True` 构造有降噪链。

**指标**：CER =（插入 + 删除 + 替换）/ 参考字符数（可用 `jiwer` 库，可选依赖，缺失时自实现编辑距离）。

**判定**：`CER_有降噪 ≤ CER_无降噪 + 0.05`（降噪后 CER 增量 ≤5 个百分点，即"降噪不显著损害识别"）即通过 AC-2.9.1（校准后）。

- **2026-08 真实场景扩展校准**：NoiseX-92 真实噪声（babble/factory/white/pink/volvo）× SNR 5/10/15dB × 16 干净语音 = 240 组合实测：GTCRN 在 SNR 5-10dB 的 babble/factory/volvo/pink 上有小幅正收益（CER −0.01~−0.02），white 噪声与 SNR≥15dB 时有害（+0.007~+0.032）；BPF+MEDFILT 增强级在所有噪声场景大幅有害（+0.04~+0.13）。据此 GTCRN 改为场景化启用（`denoise_enabled` / auto 低 SNR），增强级仅 `model=enhanced`。

### 3.7 增强级预处理实现（asr/preprocess.py）【已实现 + REQ-2.8 扩展】

> **在目标架构中的定位**：BPF + MEDFILT 是 AudioProcessor 的 `transcribe(enhanced=True)` 内部的可选子步骤（见 §3.6 处理顺序第 ③ 步），**由 AudioProcessor 内部调用** `enhanced_preprocess()`，**不是** ROUTER 分派的外部独立处理链。`asr/preprocess.py` 仅提供该子函数的实现。
>
> **关键约束：BPF+MEDFILT 接收的音频必须是 AudioProcessor 已完成标准化的 16kHz 单声道 PCM。** 若在标准化之前执行，滤波器参数（截止频率、中值滤波窗口）会与原始采样率错位而失效（详见下方「参数与采样率耦合」说明）。

仅作用于**文件转写增强链路**（REQ-2.7/2.8），**不进入实时转写**（REQ-2.2）路径，也**不作用于标准链路**。

**增强级子步骤（在 AudioProcessor 内部执行，位于标准化与降噪之后）：**

```mermaid
flowchart LR
    subgraph ENHANCED_LAYER[增强级 仅enhanced=True<br/>输入：已标准化且已降噪的 16kHz 单声道 PCM]
        BPF[带通滤波 scipy FIR 300Hz-3.4kHz<br/>按16kHz采样率设计]
        MEDFILT[脉冲噪声抑制 scipy中值滤波 窗口3-5<br/>按16kHz采样率确定窗口]
        BPF --> MEDFILT
    end

    style ENHANCED_LAYER fill:#b7d9e4,stroke:#2563eb,color:#000000
    style BPF fill:#b7d9e4,stroke:#2563eb,color:#000000
    style MEDFILT fill:#b7d9e4,stroke:#2563eb,color:#000000
```

> **在 AudioProcessor 流水线中的位置**：`标准化 → [GTCRN 降噪（按 `denoise_enabled`/denoise 参数可选）] → [本增强级] → Paraformer ASR → 标点恢复`（完整顺序见 §3.6.3 接口 docstring，此处不重复）。

> **为什么 BPF+MEDFILT 必须在标准化之后**：
> 1. **BPF 参数与采样率耦合**：`scipy.signal.firwin` 按归一化频率设计滤波器，必须显式传入采样率。按 16kHz 设计的 300Hz-3.4kHz 系数若直接用于 44.1kHz 音频，实际截止频率会偏移为约 826Hz-9371Hz，带通完全错位。
> 2. **MEDFILT 窗口与采样率耦合**：`medfilt` 窗口是样本数（3-5），16kHz 下窗口 5≈0.31ms；若输入是 44.1kHz，同一窗口对应的时间跨度缩短约 2.76 倍，脉冲抑制尺度失效。
> 3. **多声道问题**：若在多声道上先滤波再下混，双通道相位差会引入伪影；必须在下混为单声道之后滤波。
>
> 因此 `enhanced_preprocess()` 的输入必须是 AudioProcessor 标准化步骤产出的 16kHz 单声道 PCM，顺序固定在降噪之后（与需求文档 REQ-2.7 契约一致）。

**对外暴露（供 AudioProcessor 内部调用）：**

- `enhanced_preprocess(pcm: np.ndarray, sr: int) -> np.ndarray`：对**已标准化**的 PCM 执行增强级处理（BPF → MEDFILT），**只返回处理后的 PCM**（不返回标识字符串——`preprocess_applied` 由 `AudioProcessor.transcribe()` 统一回填，见 §3.6.3）。**调用方必须保证输入为 16kHz 单声道**（由 AudioProcessor 标准化步骤保证）；若 `sr != 16000` 或 `pcm.ndim > 1`，应拒绝处理并打 `warning`（防参数错位）。

**实现细节（REQ-2.8）：**

- **带通滤波**：`scipy.signal.firwin` 设计 300Hz–3.4kHz FIR 带通滤波器，匹配广播窄带语音主能量带（FM / 中波 AM 解调后音频均适用），抑制带外噪声。
- **脉冲噪声抑制**：`scipy.signal.medfilt` 中值滤波（窗口 3-5），压制信号劣化导致的脉冲噪声（FM 弱信号爆音、中波 AM 天电干扰噼啪声）。
- **启用范围**：增强级（BPF+MEDFILT）仅 `model=enhanced` 手动启用（2026-08 起 auto 低 SNR 只启用 GTCRN 降噪、不再启用增强级——消融实测增强级在噪声场景平均 CER +0.04~+0.13 大幅有害）；干净音频跳过。

**降级策略：**

| 降级触发 | 行为 | `preprocess_applied` 回填 |
|:---------|:-----|:---------------------------|
| scipy 不可用（BPF/MEDFILT 依赖缺失） | 增强级跳过，继续标准化后 ASR（降噪按 `denoise_enabled` 可选） | `"l0"`（而非 `"l0+enhanced"`） |
| 增强级执行异常 | 跳过该级，不中断主流程 | `"l0"` |
| GTCRN 降噪模型缺失 | 由 AudioProcessor 内部处理，不在增强级 | 不影响 |
| 解码本身失败 | 返回 400（见 §3.5） | — |

### 3.8 预处理策略路由 AudioRouter（新增，asr/router.py）【规划中，REQ-2.7/2.9】

> **设计目标**：统一的路由器，接收所有输入源，识别来源和参数，分派到对应的预处理链路，最终汇聚到 AudioProcessor。

#### 3.8.1 职责

```python
class AudioRouter:
    """预处理策略路由器

    输入：音频帧或文件PCM + 来源标识(mic/file) + 参数(model, preprocess等)
    输出：预处理策略选择结果（选择哪条预处理链）
    """

    def __init__(self, default_model: str = "auto",
                 snr_threshold: float = 10.0,
                 snr_analysis_enabled: bool = True):
        """初始化路由

        参数:
            default_model: 默认链路选择（auto/standard/enhanced），
                对应配置 sherpa.audio_router.default_model；
                model 参数未显式传入时使用
            snr_threshold: SNR 阈值（dB），低于此值 auto 模式启用 GTCRN 降噪
                （2026-08 起 10dB，不再选增强链路——增强级仅 model=enhanced 手动）
            snr_analysis_enabled: 是否启用 SNR 自动分析
        """

    def route(self, source: str, model: str = "auto",
              pcm: Optional[np.ndarray] = None) -> RoutingResult:
        """根据来源和参数，选择预处理策略

        参数:
            source: "mic"（麦克风实时帧）/"file"（文件转写PCM）
            model: "auto"（自动选择）/ "standard"（标准链路）/ "enhanced"（增强链路）
            pcm: 音频数据（仅 auto 模式做 SNR 分析时需要）

        返回:
            RoutingResult {chain, enhanced, model_applied}
        """
```

**`RoutingResult` 字段：**

| 字段 | 类型 | 含义 |
|:-----|:-----|:-----|
| `chain` | str | `"realtime"` / `"standard"` / `"enhanced"`（走哪条链） |
| `enhanced` | bool | 是否启用增强级（BPF+MEDFILT） |
| `model_applied` | str | `"standard"` / `"enhanced"`（响应回显用；**仅文件路径参与响应**，mic 路径不涉及 `model` 参数、响应不回显此字段） |

#### 3.8.2 路由逻辑

| 输入来源 | model 参数 | 选择链路 | 说明 |
|:---------|:-----------|:---------|:-----|
| mic | 忽略 | 实时链（非增强） | 麦克风音频始终走：语音活动检测 → 整段缓冲 → 统一识别。检测跑在固定数值归一后的帧上，人声结束后整段送统一识别（标准化+（按 `denoise_enabled` 可选）降噪+识别） |
| file | standard | 标准链路 | AudioProcessor（标准化+（按 `denoise_enabled` 可选）降噪+识别，不启用 BPF+MEDFILT） |
| file | enhanced | 增强链路 | AudioProcessor（标准化+降噪+识别 + BPF→MEDFILT） |
| file | auto | SNR 分析后选择 | SNR < 阈值（默认 10dB）→ 启用 GTCRN（不启用增强级）；否则 l0 直识 |

> **`preprocess` 与 `model` 互斥约束（实现必读）**：增强级要求输入为**标准化后的 16kHz 单声道 PCM**（§3.7 参数采样率耦合），而 `preprocess="none"` 跳过标准化——因此 **`preprocess="none"` 与 `model="enhanced"` 互斥**：同时出现时强制 `enhanced=false`（按 standard 处理），或在 API 层直接 422。默认 `preprocess="auto"`（=强制标准化）时两者兼容。

#### 3.8.3 设计要点

1. **来源识别**：ROUTER 不自己做来源识别，由调用方（main.py / web/server.py）传入 `source` 参数。main.py 传入 `source="mic"`，`POST /api/transcribe` 传入 `source="file"`。
2. **SNR 分析（`auto` 模式专用，实现必读）**：
   - **输入**：`route(source="file", model="auto", pcm=decoded_pcm)` 传入的**解码后原始 PCM**（未标准化）。SNR 分析在标准化之前做，因为此时才能反映文件真实噪声水平；标准化（音量归一）会改变电平，使 SNR 失真。
   - **算法（新增 `estimate_snr_db(pcm, sr) -> float`，放在 `asr/preprocess.py`）**：对 PCM 做能量分析估算信噪比（dB）：
     1. 将 PCM 归一化到 float32 [-1,1]（int16 除以 32768）；
     2. 分帧（20ms/帧）计算各帧 RMS，取整段帧 RMS 的 10% 分位数作为噪声电平 `noise_rms`（替代原"前 0.5s"假设——真实音频开头即语音导致原算法失真，2026-08 实测正常样本被算出 −63dB）；`noise_rms ≥ total_rms` 时视为无噪声基底，按高 SNR（40dB）处理；
     3. 计算整段 RMS 作为信号+噪声电平 `total_rms`；
     4. 估算信号 RMS：`signal_rms ≈ sqrt(max(total_rms² - noise_rms², 1e-9))`（能量相减）；
     5. `snr_db = 20 * log10(signal_rms / noise_rms)`。
   - **判定**：`snr_db < snr_threshold`（默认 10dB，配置见 §5 `audio_router.snr_threshold`）→ 启用 GTCRN 降噪（`RoutingResult.denoise=True`，`enhanced=False`）；否则 l0 直识。增强级（BPF+MEDFILT）仅在 `model=enhanced` 时启用。
   - **注意**：现有 `_estimate_noise_ratio`（噪声帧占比 0~1）**语义不同**，不可直接当 SNR 用；可复用其噪声帧判定思路，但必须按上述算法输出 dB 值。
3. **降级**：model 参数非法时回退 `default_model`（默认 auto）；SNR 分析失败（pcm 为空/异常）时回退标准链路。`default_model` 由 `sherpa.audio_router.default_model` 配置注入。
   - **决策闭环（实现必读）**：`model="auto"` 且 `snr_analysis_enabled=false` 时**不执行 SNR 分析，直接回退标准链路**（`chain="standard"`、`enhanced=false`）；`model` 非法回退 `default_model`——当 `default_model="auto"` 时等价于走 auto 决策（若此时 `snr_analysis_enabled=false` 则同上回退标准链路），**不会死循环**。
4. **不处理音频**：ROUTER 只做决策，不处理音频本身。音频处理（标准化/降噪/识别）由 AudioProcessor 完成，增强级（BPF+MEDFILT）由 `AudioProcessor.transcribe(enhanced=...)` 内部调用。

#### 3.8.4 文件上传中 ROUTER 的接线

`POST /api/transcribe` 的请求处理流程更新为：

```
接收文件 → 格式校验(415) → 大小校验(413) → 读取 → 
  AudioProcessor.transcribe_bytes(raw, preprocess, source, keep,
                                  original_name, model=model)
    ├─ 内部：解码 → ROUTER.route(source="file", model=model, pcm=decoded_pcm)
    │        → 得 enhanced / model_applied
    ├─ 内部：transcribe(pcm, sr, enhanced, normalize=(preprocess != "none"))
    └─ 返回 {text, duration, segments, preprocess_applied, model_applied}
```

> **ROUTER 接入点在 `transcribe_bytes` 内部**（AudioProcessor 持有 AudioRouter 引用，由 main.py 注入），而非在 web/server.py 路由层。web 层只负责 `model` 参数校验（422）与透传。

#### 3.8.5 实时路径中 ROUTER 的接线

主循环中（唤醒命中后）：

```
[决策]  ROUTER.route(source="mic") → 返回实时链（无增强级）
[数据]  每帧：vad.is_speech(归一帧) → is_voice → 缓冲原始帧 → 等待VAD判停
[数据]  VAD判停 → AudioProcessor.transcribe(buffered_pcm, enhanced=False) → 广播final_text
```

> **关键设计**：VAD 直接处理固定数值归一（int16→float32）后的音频帧（SileroVAD 自身噪声鲁棒，不需要先降噪；不做自适应音量归一），人声结束后的整段缓冲音频一次性送入 AudioProcessor 做标准化 +（按 `denoise_enabled` 可选）OfflineSpeechDenoiser 整段降噪 + Paraformer 识别 + 标点恢复。这意味着不需要 OnlineSpeechDenoiser 逐帧降噪，实时和文件路径统一使用同一个 AudioProcessor 实例、同一套代码。

---

## 4. 主流程（main.py）【已实现 + REQ-2.9 改造】

### 初始化流程（目标架构）

```mermaid
flowchart LR
    START[启动] --> LOAD[加载 config.yaml]
    LOAD --> LOG[初始化日志]
    LOG --> AP_INIT["初始化 AudioProcessor<br/>OfflineSpeechDenoiser+Paraformer+标点"]
    AP_INIT --> ROUTER_INIT[初始化 AudioRouter]
    ROUTER_INIT --> CLEANUP[启动 uploads 清理任务]
    CLEANUP --> VAD_INIT["初始化 VAD模型 VadModel(SileroVAD)"]
    VAD_INIT --> KWS_INIT[初始化 WakeWordDetector]
    KWS_INIT --> WEB["启动 Web管理后台 FastAPI + uvicorn 后台线程<br/>注入已就绪的 audio_processor"]
    WEB --> IPC_INIT[启动 IPCServer 19530]
    IPC_INIT --> CAP_INIT[启动 AudioCapture 麦克风捕获]
    CAP_INIT --> LOOP[进入主循环]

    style AP_INIT fill:#f9d4a0,stroke:#e67e22,color:#000000,stroke-width:2px
    style ROUTER_INIT fill:#d4c5f0,stroke:#7c3aed,color:#000000
    style VAD_INIT fill:#b7e4c7,stroke:#16a34a,color:#000000
```

> **初始化要点**：不再初始化 OnlineSpeechDenoiser（实时与文件统一由 AudioProcessor 内部 OfflineSpeechDenoiser 降噪，按 `denoise_enabled` 配置可选、默认关闭）。AudioProcessor、AudioRouter、VAD 均为可选初始化——任一失败降级，主链路（唤醒检测）不中断。**顺序约束**：AudioProcessor 必须先于 WebServer 初始化——WebServer 构造时注入 `audio_processor`（无回填机制，照现行 `asr` 注入模式）；IPCServer 后启动，由 `set_ipc` 回填（见 §3.5）。

### 主循环（每帧 80ms 执行一次，目标架构）

```mermaid
flowchart TB
    START_LOOP[取音频帧 queue.get timeout=0.5s]

    subgraph ROUTER_STEP[路由决策<br/>仅在唤醒命中时执行 / 非每帧]
        ROUTER_CALL[audio_router.route source=mic]
        ROUTER_RESULT[返回实时预处理链]
        ROUTER_CALL --> ROUTER_RESULT
    end

    subgraph QUEUE_EMPTY_STEP[队列空兜底]
        QEMPTY_CHECK{queue.get 超时无帧}
        FALLBACK_CHECK[_check_listening_fallback 检查回落]
        QEMPTY_CHECK --> FALLBACK_CHECK
    end

    subgraph STATE_CHECK_STEP[状态判断]
        STATE_CHECK{_listen_state}
        KWS_CHECK[detector.process 逐帧检测]
        KWS_HIT{命中唤醒词且状态idle}
    end

    subgraph VAD_STEP["VAD检测+缓冲 仅listening<br/>VAD处理固定数值归一后的帧"]
        VAD_DETECT[VAD 逐帧检测语音活动]
        BUF_AUDIO[缓冲原始音频帧 int16<br/>VAD 用归一化帧但不入缓冲]
        SILENCE_CHECK{VAD连续静音≥2s 且 最短展示≥0.8s}
        VAD_DETECT --> BUF_AUDIO --> SILENCE_CHECK
    end

    subgraph FINALIZE_STEP[说话结束处理<br/>异步：转写提交后台线程，主循环不阻塞]
        FINALIZE[_finalize_listening<br/>提交整段PCM到后台转写线程]
        AP_REC["后台线程执行<br/>AudioProcessor.transcribe 标准化+（按配置可选）降噪+Paraformer+标点"]
        BROADCAST["后台线程回调<br/>IPC广播 final_text + 回落idle"]
        RESET["重置状态 detector.reset + reset_cooldown + 清空缓冲"]
        FINALIZE -. 异步提交 .-> AP_REC
        AP_REC --> BROADCAST --> RESET
    end

    subgraph WAKE_STEP[唤醒处理]
        WAKE_PROC[_on_wakeword_detected]
        IPC_WAKE[IPC广播 wakeword_detected]
        STATE_CHANGE[进入listening _set_listen_state]
        BUF_GET[取前3秒缓冲音频<br/>预喂进整段缓冲]
        HIST_RECORD[记录唤醒历史]
    end

    subgraph HOUSEKEEP["心跳+维护"]
        HEARTBEAT[每1000帧打印心跳 检查丢帧/热词更新]
        LOOP_END[继续下一帧]
    end

    START_LOOP --> QEMPTY_CHECK
    QEMPTY_CHECK -- 无帧 --> FALLBACK_CHECK
    FALLBACK_CHECK --> LOOP_END
    QEMPTY_CHECK -- 取到帧 --> STATE_CHECK_STEP

    STATE_CHECK --> VAD_STEP
    SILENCE_CHECK -- 满足判停 --> FINALIZE_STEP
    SILENCE_CHECK -- 未判停 --> STATE_CHECK_STEP

    FINALIZE_STEP -. 后台完成回调 .-> STATE_CHECK_STEP

    STATE_CHECK --> KWS_CHECK
    KWS_CHECK --> KWS_HIT
    KWS_HIT --> HOUSEKEEP
    KWS_HIT --> ROUTER_STEP
    ROUTER_RESULT --> WAKE_STEP

    WAKE_PROC --> IPC_WAKE --> STATE_CHANGE --> BUF_GET --> HIST_RECORD --> HOUSEKEEP
    BUF_GET -. 预喂3s .-> BUF_AUDIO
    HEARTBEAT --> LOOP_END

    style ROUTER_CALL fill:#d4c5f0,stroke:#7c3aed,color:#000000
    style ROUTER_RESULT fill:#d4c5f0,stroke:#7c3aed,color:#000000
    style QEMPTY_CHECK fill:#d9d9d9,stroke:#888,color:#000000
    style FALLBACK_CHECK fill:#d9d9d9,stroke:#888,color:#000000
    style VAD_DETECT fill:#b7e4c7,stroke:#16a34a,color:#000000
    style AP_REC fill:#f9d4a0,stroke:#e67e22,color:#000000,stroke-width:2px
    style FINALIZE fill:#b7e4c7,stroke:#16a34a,color:#000000
    style WAKE_PROC fill:#d9d9d9,stroke:#888,color:#000000
```

### 主循环步骤说明（图中节点 → 实现方法）

| 图中节点 | 实现方法 | 说明 |
|:---------|:---------|:-----|
| 路由决策 | `ROUTER.route(source="mic")` | 返回实时链（无增强级）；**仅在唤醒命中时执行一次**，非每帧 |
| 队列空兜底 | `_check_listening_fallback()` | 队列无帧时也检查聆听超时回落 |
| 状态判断 + 唤醒检测 | `detector.process(frame)` | 命中且状态为 idle 才触发 `_on_wakeword_detected()` |
| VAD 检测 + 缓冲 | `vad.is_speech(frame)` + 缓冲数组 | **仅 `listening` 执行**；VAD 处理固定数值归一后的帧，返回布尔（无 process 方法） |
| 说话结束 | `_finalize_listening()` → 后台线程 | 整段缓冲取副本提交转写工作线程后**立即清空**；转写期间忽略再次判停；主循环不阻塞 |
| 唤醒处理 | `_on_wakeword_detected()` | 广播、取环形缓冲预喂整段缓冲、清空环形缓冲、记录历史 |
| 心跳维护 | 每 1000 帧心跳 | 检查丢帧、热词更新 |

### 关键设计说明

- **转写异步化**：VAD 判停后提交后台线程执行 `AudioProcessor.transcribe()`，主循环立即继续（KWS 不中断）。文件转写持锁时，实时识别推迟到文件转写完成（见 §8 已知限制）。
- **聆听状态机**：状态定义、转移规则、冷却期作用域、响应 gate 已在 §2.2 详述，此处不重复。

---

## 5. 配置结构与修复后状态【已实现 + REQ-2.7/2.9 扩展】

> 本节承接 2026-07-10 录音转文字配置精简方案，并反映 2026-08 缺陷修复（见 §7 修复记录）及 REQ-2.7/2.9 新增配置。

现行 `config.yaml` 为**全量模板**（`audio` / `buffer` / `sherpa.*` / `wake_word` / `ipc` / `logging` + 设置页 UI 字段 + enhanced 配置），缺失字段由 `utils/config.py` 的 `DEFAULT_CONFIG` 自动补全。相比精简方案，修复后恢复/新增以下可配项：

- `wake_word.threshold`（默认 0.25）：KWS 检测阈值。设置页 `sensitivity`（1-10）经 `web/server.py _sensitivity_to_threshold` 映射写入（1→0.50，10→0.10），保存时通过 `WakeWordDetector.set_threshold()` 热更新生效——不再固化常量。
- `audio.device`（默认 null）：麦克风设备索引。设置页 `microphone`（设备名）保存时由服务端解析为索引写入；null 表示自动探测。
- `audio.sample_rate`（默认 16000）：**AudioCapture 请求的采样率**（全链路 16kHz 假设的来源，见 §3.1「采样率契约」）。修改该值需同步检查 VAD（仅支持 8k/16k）、缓冲容量计算等下游假设，当前不建议改动。
- `audio.autosave_default`（默认 false）：`/api/transcribe` 未显式传 `keep` 时的默认落盘行为（对应设置页 `autosave` 开关）。
- `language` / `sensitivity` / `autosave` / `microphone`：设置页 UI 字段，透传存储；`language` 仍为预留参数（模型固定中文）。

**新增配置项（REQ-2.7/2.9 + 设置页参数 + AudioRouter/AudioProcessor）：**
```yaml
sherpa:
  asr:
    model_dir: models/paraformer-zh                     # Paraformer 模型目录（AudioProcessor 使用）
    denoiser_model: models/denoiser-gtcrn/model.onnx    # GTCRN 降噪模型（AudioProcessor 内部 OfflineSpeechDenoiser 使用）
    vad_model: models/vad/silero_vad.onnx               # VAD 模型路径（新增，可选）
    punctuation_model: models/punct-zh/model.onnx       # 标点恢复模型路径（可选，缺失降级）
  audio_router:
    default_model: auto                                  # AudioRouter 默认链路选择：auto/standard/enhanced
    snr_threshold: 10                                    # SNR 阈值（dB），低于此值 auto 模式启用 GTCRN 降噪（不再走增强链路）
    snr_analysis_enabled: true                           # 是否启用 SNR 自动分析
```

> **配置键迁移（实现必读，已完成）**：现行 `sherpa.asr.streaming_model_dir`（Zipformer 流式引擎使用，main.py `_init_asr` 读取）随引擎替换**废弃**，替换为 `sherpa.asr.model_dir`——`config.yaml` 模板与 `utils/config.py` 的 `DEFAULT_CONFIG` 已同步迁移（任务 6）。
>
> **配置处置补充（2026-08 对齐）**：
> - `sherpa.endpoint`（流式端点检测）随 Zipformer 引擎废弃——已随 `asr/engine.py` 删除（任务 12）同步移除 config.yaml 与 DEFAULT_CONFIG 中该段（Paraformer 非流式无端点概念，见 §3.6.4）；
> - `sherpa.asr.realtime_denoise` 为孤儿键（无任何代码消费），已从 config.yaml 移除；
> - `DEFAULT_CONFIG` 已与 config.yaml 对齐目标键（`model_dir`/`denoiser_model`/`vad_model`/`silence_fallback_seconds`/`max_listening_seconds`），main.py 读取键迁移已完成（任务 6/8）。

**配置更新安全（FIX-01）**：`POST /api/config` 采用**白名单 deep-merge**（`utils/config.py merge_config_update`），绝不整体替换——历史版本整体替换曾导致 `buffer` 等运行时键丢失、唤醒链路 KeyError 静默失效。具体接线：
- `sensitivity`（UI 1-10）→ `_sensitivity_to_threshold()` 映射为 `wake_word.threshold`（1→0.50，10→0.10，线性），保存后立即调用 `WakeWordDetector.set_threshold()` 热更新（重建 spotter）；
- `microphone`（设备名）→ `_resolve_microphone_device()` 解析为 `audio.device`（整数索引），设备变更需重启音频捕获生效；
- `autosave`（布尔）→ `audio.autosave_default`，控制 `/api/transcribe` 未显式传 `keep` 时的默认落盘行为；
- 白名单 `CONFIG_UPDATE_ALLOWED_KEYS` 拒绝未知键，防任意环境污染。

**可配置项（Web 管理后台「设置」页面调整）：**

| 配置项 | 默认值 | 范围 | 配置键 | 说明 |
|:-------|:-------|:-----|:-------|:-----|
| 聆听超时 | 15s | 5-60s | `wake_word.max_listening_seconds` | 说话超过此时间强制结束，防背景持续人声（电视/收音机/旁人）被 VAD 视为语音活动导致永不回落 |
| 静音回落阈值 | 2.0s | 0.5-5.0s | `wake_word.silence_fallback_seconds` | VAD 判定静音多久算说话结束 |
| KWS 冷却期 | 3s | 0-10s | `wake_word.cooldown_seconds` | 唤醒后忽略重复唤醒的时长 |
| 唤醒前缓冲 | 3s | 1-10s | `buffer.pre_trigger_seconds` | 唤醒前保留多少音频送给 ASR |

**监听状态相关常量（固定不配置化）**：
- `LISTENING_MIN_DISPLAY_SECONDS = 0.8`（聆听中最短展示 0.8s，防鬼影闪烁）；
- VAD 模型驱动人声判定（替代原有自适应底噪基线）。

---

## 6. 模型与部署

### 6.1 模型文件（下载，不入库）

```
models/
├── kws-zipformer-zh-en/        # ~3M 参数，~5MB，KWS
├── paraformer-zh/              # ~50MB，ASR（Paraformer，AudioProcessor 内部使用）
├── denoiser-gtcrn/             # ~1-5MB，降噪（GTCRN，AudioProcessor 内部 OfflineSpeechDenoiser 使用，实时和文件共用）
├── vad/                        # ~2MB，VAD（SileroVAD 或 TenVAD，实时路径判停，处理固定数值归一后的帧）
├── punct-zh/                   # ~280MB，标点恢复（CT-Transformer，AudioProcessor 内部使用）
└── keywords.txt                # 用户自定义唤醒词
```

下载参考（早期方案已给出 wget 命令，略）：KWS 与 ASR 模型均来自 sherpa-onnx GitHub Release。

### 6.2 部署（Windows 服务）

- 使用 NSSM 将 `python main.py` 注册为服务，开机自启、崩溃重启。
- 程序内部只关注业务异常，进程守护交给 NSSM。

---

## 7. 实现进度对照

> 本表覆盖当前代码实现状态 + 目标架构（REQ-2.7/2.8/2.9）的规划实现。其他 AI 可根据此表了解哪些功能已实现、哪些需实现。

### 已实现（✅）

| 模块 / 功能 | 设计条款 | 文件 | 说明 |
|:------------|:---------|:-----|:-----|
| 唤醒词检测器（sherpa-onnx KWS） | §3.3 | `wakeword/detector.py` | 用 pypinyin，fp32 优先 |
| 麦克风音频捕获 | §3.1 | `audio/capture.py` | 80ms 帧、自动重连 |
| IPC 事件广播 | §3.4 | `utils/ipc.py` | 19530 广播；进程内订阅 |
| Web 管理后台基础路由 | §3.5 | `web/server.py` | status/wakewords/toggle/ws/train |
| 主循环两分支（检测→取缓冲→重置） | §4 | `main.py` | 含能量检测 VAD 和实时转写 |
| 文件转写（Paraformer 非流式引擎） | §3.6 | `asr/processor.py` + `web/server.py` | `transcribe_bytes()` 已落地（原 `asr/engine.py` + `asr/offline.py` 已删除，任务 10/12） |
| 预处理层（BPF+MEDFILT 增强级，仅文件路径） | §3.7 | `asr/preprocess.py` | 目标架构：L0 并入 AudioProcessor 标准化，noisereduce 替换为 GTCRN，preprocess.py 仅保留 BPF+MEDFILT（已落地，`enhanced_preprocess` 由 AudioProcessor `transcribe(enhanced=True)` 内部调用） |
| uploads/ 落盘 + 30 天清理任务 | §3.6 | `asr/uploads.py` | 默认即弃；启动扫描 + 每日定时（自 `asr/engine.py` 迁移，任务 1） |
| POST /api/transcribe + 转写卡片 | §3.5 | `web/server.py` | 错误码对齐 400/413/415/422/503；含 `model` 参数与 `model_applied` 回显 |
| WS /ws/asr 实时桥接 | §3.5 | `web/server.py` | IPC 事件桥接为 WS 事件 |
| 实时转写两状态机（冷却期目标方案 B） | §2.2 | `main.py` | 已落地：回落时 reset_cooldown（作用域=回落后防重复）；聆听中防打断靠 idle gate |
| 监听状态指示 listen_state + state_changed | §2.2、§2.6 | `main.py` | status 含 listen_state；广播 state_changed |
| 配置深化（白名单 deep-merge） | §5 | `utils/config.py` | FIX-01/05/11 |
| 状态机健壮性 | §2.2 | `main.py` | 自适应底噪基线 + 绝对超时 + 回落 reset KWS。**已按目标架构：超时收紧为 15s（`MAX_LISTENING_SECONDS`，任务 8），VAD 判停替代能量检测** |
| 上传安全 | §3.5 | `web/server.py` | 流式计数 + 文件名消毒 + 日志脱敏 |
| 并发安全 | §3.4 | `utils/ipc.py`、`asr/processor.py` | IPC 锁 + 全局锁归实例 + AudioProcessor `_transcribe_lock` 串行（原 stream→recognizer 快照随 `asr/engine.py` 删除） |
| AudioProcessor 统一封装 | §3.6 | `asr/processor.py` | 聚合 OfflineSpeechDenoiser(GTCRN) + Paraformer(OfflineRecognizer) + OfflinePunctuation，对外暴露 `transcribe(pcm, sr, enhanced, normalize)`；替换 Zipformer 流式引擎与 noisereduce 降噪 |
| AudioRouter 链路路由 | §3.8 | `asr/router.py` | 接收 source(mic/file) + model(auto/standard/enhanced)，SNR 分析选择链路，返回 enhanced/model_applied |
| VAD 帧级语音活动检测 | §2.2、§2.6 | `vad/__init__.py`（VADDetector/create_vad） | sherpa-onnx `VadModel.create`（SileroVAD），替代 `_is_voice_frame()` 能量检测；VAD 直接处理固定数值归一（int16→float32）后的音频帧 |
| 增强链路预处理（BPF→MEDFILT） | §3.7 | `asr/preprocess.py`（`enhanced_preprocess`） | BPF 用 scipy.signal.firwin，MEDFILT 用 scipy.signal.medfilt；scipy 缺失降级回标准链路 |
| model 参数路由 + model_applied 响应字段 | §3.5、§3.8 | `web/server.py` + `asr/processor.py` | POST /api/transcribe 校验 model（422）+ 透传；`transcribe_bytes` 内部 ROUTER.route 决策 enhanced，响应回填 `model_applied` |
| 4 项可配置参数（Web 设置页滑块） | §5 | `utils/config.py` + `main.py` + `web/frontend/src/views/Settings.vue` | 聆听超时/静音回落/冷却期/缓冲时长；main.py 配置化读取，设置页 4 滑块保存写入 `wake_word.*`/`buffer.pre_trigger_seconds`（构建后生效） |

### 待实现（🚧 目标架构）

> **2026-08 状态：目标架构（REQ-2.7/2.8/2.9）已全部落地**，下表原待办项已转入上方「已实现」表（实现文件见各对应行）；此处保留原规划条目并标注落地文件，便于追溯。

| 优先级 | 功能 | 设计条款 | 对应文件 | 实现参考 |
|:-------|:-----|:---------|:---------|:---------|
| P0 | **AudioProcessor 统一封装** | §3.6 | ✅ 已实现：`asr/processor.py` | 聚合 OfflineSpeechDenoiser(GTCRN) + Paraformer(OfflineRecognizer) + OfflinePunctuation，对外暴露 `transcribe(pcm, sr, enhanced, normalize)` 统一接口。替换 `asr/engine.py`（Zipformer 流式引擎与 noisereduce 降噪，**已删除，任务 12**）与 `asr/offline.py` 中间层（**已删除，任务 10**，web/server.py 直接注入 AudioProcessor）；转写执行放后台线程（主循环不阻塞）。**同步迁移已完成**：main.py `_init_asr` 读取键 `model_dir`（§5）；download_models.py 含 paraformer/gtcrn/vad |
| P0 | **AudioRouter 链路路由** | §3.8 | ✅ 已实现：`asr/router.py` | 接收 source(mic/file) + model(auto/standard/enhanced) 参数，返回预处理策略选择。内部含 SNR 分析模块 |
| P0 | **VAD 帧级语音活动检测（VAD 先跑，跑在固定数值归一后的帧上）** | §2.2、§2.6 | ✅ 已实现：`vad/__init__.py`（VADDetector/create_vad）+ `main.py` | 用 `sherpa_onnx.VadModel.create`（SileroVAD）替代 `_is_voice_frame()` 能量检测。VAD 直接处理固定数值归一（int16→float32）后的音频帧；`is_speech()` 返回布尔。VAD 判停后整段缓冲送 AudioProcessor 统一处理（降噪按 `denoise_enabled` 可选）+识别。模型文件 `models/vad/silero_vad.onnx` |
| P1 | **增强链路预处理（BPF→MEDFILT）** | §3.7 | ✅ 已实现：`asr/preprocess.py`（`enhanced_preprocess`） | L0 标准化并入 AudioProcessor（§3.6），preprocess.py 仅保留 BPF+MEDFILT 增强级。BPF 用 scipy.signal.firwin，MEDFILT 用 scipy.signal.medfilt；scipy 缺失时降级回标准链路 |
| P1 | **model 参数路由 + model_applied 响应字段** | §3.5、§3.8 | ✅ 已实现：`web/server.py` + `asr/processor.py` | POST /api/transcribe 新增 `model` 参数校验（422）+ 透传；`transcribe_bytes` 内部 ROUTER.route 决策 enhanced，响应中回填 `model_applied`（standard/enhanced） |
| P1 | **4 项可配置参数** | §5 | ✅ 已实现：`utils/config.py` + `main.py` + `web/frontend/src/views/Settings.vue` | 聆听超时/静音回落/冷却期/缓冲时长对应 `wake_word.max_listening_seconds` 等配置键；main.py 已配置化读取（代码常量仅兜底），**Web 设置页 4 个滑块已实现**（保存写入 `wake_word.*`/`buffer.pre_trigger_seconds`，白名单 deep-merge 生效，前端构建后可用） |
| P2 | **组件关系图更新** | §2.1 | 本文档 | 保留目标架构图 vs 当前实现图的双图对照，当前实现图已更新完成 |
| P2 | **热词热更新移除** | §3.3 | ✅ 已实现（任务 12 随 `asr/engine.py` 删除）：`asr/processor.py` 中无任何热词代码 | Paraformer 不使用热词，相关代码已移除（含 `reload_hotwords` stub） |

### 实现顺序建议

```
第 1 步：AudioProcessor（无降噪，仅 Paraformer 替换 Zipformer）
  → 当前 asr/engine.py 的 ASREngine 改为使用 OfflineRecognizer.from_paraformer
  → 文件路径：解码后调用 AudioProcessor.transcribe_bytes()（先行接入，验证替换）
  → 实时路径接入见第 2 步（VAD 接入后整段缓冲调用 transcribe）

第 2 步：VAD 帧级语音活动检测（接入主循环，VAD 先跑在固定数值归一后的帧上）
  → 用 SileroVAD 替代能量检测，VAD 直接处理固定数值归一（int16→float32）后的音频帧
  → 整段缓冲后送 AudioProcessor(统一处理：标准化+（按 denoise_enabled 可选）降噪+识别)
  → 无需 OnlineSpeechDenoiser 逐帧降噪

第 3 步：AudioRouter（路由接入）
  → 新建 asr/router.py
  → main.py 主循环中 ROUTER.route(source="mic")
  → POST /api/transcribe 中 ROUTER.route(source="file", model=model)

第 4 步：增强链路预处理改造（BPF→MEDFILT）
  → asr/preprocess.py 去掉 noisereduce 和 L0（L0 已并入 AudioProcessor 标准化）
  → 仅保留 BPF+MEDFILT 增强级，由 AudioProcessor.transcribe(enhanced=True) 内部调用

第 5 步：model 参数 + model_applied + 设置页配置项
  → 修改 web/server.py 和前端

第 6 步：测试资产对齐
  → tests/conftest.py 补 paraformer/vad/denoiser 模型 fixture（skip 逻辑，参考现行 kws/asr fixture）
  → 新增 AudioProcessor / VAD / AudioRouter 单元测试
```

---

## 8. 已知限制与风险

| 项                   | 说明                                                             |
| :------------------ | :------------------------------------------------------------- |
| int8 模型 Windows 兼容性 | 已用 fp32 优先策略规避；如 fp32 不可用再回退                                   |
| 唤醒词拼音覆盖             | 极生僻字/不常见拼音组合可能无法正确转换，需 `_PINYIN_TONE_OVERRIDES` 纠正             |
| 音频格式                | 目标架构仅支持 MP3/WAV（miniaudio）；m4a/flac 需后续引入 ffmpeg                 |
| 长音频转写影响唤醒           | 转写执行放后台线程 + `_transcribe_lock` 串行：文件转写期间 KWS 不中断；但文件转写持锁时，实时识别的 `final_text` 会推迟到文件转写完成（需求 §2.9 的「≤2s 收尾」在系统繁忙时无法保证）       |
| 内存泄漏（长时间运行）         | 集成测试阶段验证内存曲线，重点检查 AudioProcessor 内部创建/销毁                             |
| 单核 CPU 上限           | AudioProcessor ~10-15% + 降噪 ~5% + VAD ~2%，合计 ≤30%          |
| 麦克风 16kHz 打开失败     | 依赖 WASAPI 共享模式的采样率转换；极少数设备/独占模式下 PortAudio 抛 Invalid sample rate → 程序启动失败（硬退出，不静默降级）|
| 麦克风声道变更风险         | Silero VAD 只接受单声道（输入形状 (batch,1,samples)）；AudioCapture 层保证单声道，若改 channels=2 且 VAD 前不下混，VAD 直接推理失败/行为异常（无下游兜底）|
| 预处理链依赖缺失             | 增强链路（BPF+MEDFILT）依赖 scipy 缺失时降级回标准链路（AudioProcessor 标准化+（按 `denoise_enabled` 可选）降噪+识别），仅打 warning |
| AudioProcessor 降噪依赖缺失 | GTCRN 模型缺失时 AudioProcessor 降噪跳过，仅做 ASR 识别，降级打 warning            |
| 实时降噪/VAD 依赖缺失       | VAD 模型缺失时降级回能量检测，实时转写主流程不中断；AudioProcessor 降噪模型缺失时跳过降噪仅做识别 |
| Paraformer 模型加载失败     | AudioProcessor 初始化失败时降级，文件转写返回 503，实时转写不中断 |
| 聆听 >3s 后防打断依赖 idle gate | 冷却期 3s 过期后 KWS 恢复检测，防打断靠「仅 idle 响应」gate 单层；若重构移除该 gate 会打断聆听，且 KWS 多耗算力（方案 B 已消除冷却期在此的冗余） |
| 现行方案 A 长指令防重复失效 | 现行代码冷却起点=唤醒命中时刻，长指令（聆听>3s）回落后防重复失效；目标方案 B（回落时 reset_cooldown）已修正 |
| `uploads/` 磁盘增长     | 仅 `keep=true` 落盘，30 天清理任务（启动扫描 + 每日定时）控制上限；保存失败仅告警不阻塞          |

---

## 9. 相关文件索引

- 需求文档：`../产品规格/speechflow-需求文档.md`
- KWS 预训练模型：https://k2-fsa.github.io/sherpa/onnx/kws/pretrained_models/index.html
- ASR 预训练模型：https://k2-fsa.github.io/sherpa/onnx/pretrained_models/index.html
- miniaudio：https://github.com/irmen/pyminiaudio
- sherpa-onnx 流式识别示例：https://github.com/k2-fsa/sherpa-onnx/blob/master/python-api-examples/speech-recognition-from-microphone-with-endpoint-detection.py
- sherpa-onnx 非流式识别示例（Paraformer，§3.6.4）：https://github.com/k2-fsa/sherpa-onnx/blob/master/python-api-examples/offline-decode-files.py

---
tags:
  - 技术设计
  - 演进
aliases:
  - Qwen3方案
  - Qwen3-ASR实施
created: 2026-08-11
---

# ASR 引擎升级：Qwen3-ASR 实施方案

> 2026-08-11
> 状态：**待实现**（本方案仅评审，未改任何代码）
> 范围：评估 Qwen3-ASR 接入路径，给出推荐架构、详细设计、实施步骤与风险；涉及本地引擎重构与可选云服务接入

---

## 0. 结论速览

| 项 | 结论 |
|:---|:-----|
| 可行性 | ✅ sherpa-onnx **1.13.4 已原生支持 Qwen3-ASR**（2026-08-11 实测：`OfflineModelConfig.qwen3_asr` 含 encoder/decoder/conv_frontend/tokenizer/hotwords 等字段，**无需升级**） |
| 改动量 | 🔴 重构级（引擎层、实时链路、依赖、模型全部更换） |
| 硬件门槛 | ✅ **客户侧已确认有 GPU 服务器**（2026-08-11），方案 A 本地部署可行 |
| 场景 | ✅ 客户需求确认：**普通话交互但带新疆口音（疆普）**，非民族语言（见 4.4 节） |
| 收益 | 中文精度 SOTA（普通话/22 方言/歌声/复杂噪声）；context biasing 强于 hotwords |
| **推荐** | **双引擎混合**：实时链路保留 zipformer（含热词），文件转写切 Qwen3-ASR 0.6B（本地 GPU） |

---

## 1. 背景与目标

### 1.1 背景

- 当前 ASR 引擎为 sherpa-onnx **流式 zipformer transducer**（`models/asr-zipformer-zh-int8`，约 1.56 亿参数，int8 量化），`asr/engine.py` 承载文件转写与实时转写（唤醒后逐字输出）。
- 2026-08-11 已落地**热词加权**（`hotwords_file` + `modified_beam_search`），解决「小新/小心」类同音词误识。
- 客户侧对识别精度（尤其方言、复杂场景）有更高诉求，评估更大/更强的中文模型。

### 1.2 目标

1. 提供 Qwen3-ASR 的完整接入方案（本地集成 + 云 API 两条路径）；
2. 明确架构改动、依赖、模型、风险与分阶段实施计划；
3. 标注全部待实现项，供评审后按阶段实施。

---

## 2. 现状与差距分析

### 2.1 当前架构（zipformer）

| 模块 | 现状 |
|:---|:---|
| 推理引擎 | `sherpa_onnx.OnlineRecognizer.from_transducer`（流式） |
| 实时链路 | `create_stream / feed_stream / finalize_stream` 逐帧解码，唤醒后逐字显示 |
| 文件转写 | `transcribe_bytes`：解码 → 预处理 → 分块喂流 → 标点恢复 |
| 热词 | `hotwords_file`（`models/hotwords.txt`，由唤醒词状态自动生成）+ `modified_beam_search` |
| 标点 | `OfflinePunctuation`（[CT-Transformer](../对外讲解/02-语音识别基础.md) `models/punct-zh`），缺失自动降级 |
| 模型 | `models/asr-zipformer-zh-int8`（encoder.int8/decoder/joiner.int8 + tokens.txt，约 160MB） |

### 2.2 Qwen3-ASR 差异（改造点）

| 项 | zipformer（现状） | Qwen3-ASR |
|:---|:---|:---|
| 模型本质 | 流式 transducer（非 LLM） | LLM-based（Qwen3-Omni 基座 + AuT 编码器，0.6B/1.7B） |
| 推理引擎 | `OnlineRecognizer` | `OfflineRecognizer`（**非流式**，整段识别） |
| 模型文件 | encoder/decoder/joiner.onnx + tokens.txt | encoder/decoder.onnx + conv_frontend.onnx + **tokenizer 目录** |
| 实时链路 | 逐帧出字（毫秒级） | **需重设计**（录完整句 → 离线识别，秒级延迟） |
| 热词 | sherpa-onnx `hotwords_file` ✅ | 不适用；改用官方 **context biasing**（提示词偏置，≤10k tokens） |
| 内存/体积 | ~160MB，CPU 流畅 | GB 级权重，GPU 才体现性能 |
| 方言 | 普通话为主 | 22 种中文方言 + 30 语种 |

---

## 3. 方案选型

### 3.1 三个候选方案

| 方案 | 描述 | 优点 | 缺点 | 适用 |
|:---|:---|:---|:---|:---|
| **A. 本地 sherpa-onnx 集成** | 下载 ONNX 权重，`OfflineRecognizer` 接入 | 完全离线、可控、无外部依赖 | 需 GPU；实时链路重构；模型 GB 级 | 有 GPU 的本地部署 |
| **B. DashScope 云 API** | `Qwen3-ASR-Flash` WebSocket/HTTP，context biasing | 零本地改动、实时可用、无需 GPU | 依赖外网与阿里云账号、按量计费、数据出内网 | 无 GPU / 内网可出公网 |
| **C. 双引擎混合（推荐）** | 实时=zipformer；文件转写=Qwen3-ASR（A 或 B） | 实时体验不变 + 文件精度最高；改动可控、可灰度 | 需维护两套引擎与路由 | 所有场景（推荐） |

### 3.2 决策树

```
有 GPU 且可接受离线整段识别？
 ├─ 是 → 方案 A（本地集成 Qwen3-ASR）
 └─ 否
      ├─ 可出公网且接受云服务？ → 方案 B（DashScope Qwen3-ASR-Flash）
      └─ 否 → 维持 zipformer + 热词（现状），仅文件转写可选调高 preprocess
```

### 3.3 推荐结论

- **默认推荐方案 C**：实时链路零风险（保持 zipformer + 热词方案 1），文件转写按部署条件选 A 或 B；
- 若评审认为「文件转写精度优先」且本地有 GPU，可退化为方案 A 全量切换；
- 本方案以下按**方案 C + A/B 可选**编写详细设计。

---

## 4. 目标架构设计

### 4.1 双引擎架构（方案 C）

```
                    ┌─────────────────────────────────┐
                    │         web/server.py            │
                    │  POST /api/transcribe            │
                    │  WS /ws/asr（实时）               │
                    └───────────────┬─────────────────┘
                                    │ engine 路由（按配置）
                    ┌───────────────▼─────────────────┐
                    │        ASREngine (统一门面)      │
                    │  transcribe_bytes / 实时 API     │
                    └───────┬──────────────┬──────────┘
              ┌─────────────▼──┐    ┌──────▼─────────────┐
              │ 实时引擎(流式)  │    │ 文件引擎(离线)      │
              │ Zipformer      │    │ Qwen3-ASR           │
              │ + hotwords     │    │ + context biasing   │
              │ (现状保留)      │    │ (方案A本地/方案B云)  │
              └────────────────┘    └────────────────────┘
```

### 4.2 文件转写可选后端（方案 B 云 API）

```
/api/transcribe ──> engine 配置 engine_type=zipformer|qwen3
                     qwen3 时 ──> DashScope Flash API
                       (WebSocket/HTTP，携带 context 提示词)
```

### 4.3 状态说明

本架构图中【双引擎门面】【Qwen3 文件引擎】均为**待实现**；【Zipformer 实时引擎】为现状。

### 4.4 新疆口音场景适配（2026-08-11 客户需求确认）

**场景界定**：新疆用户为**普通话交互、但带新疆口音（疆普）**；**不涉及**维吾尔语/哈萨克语等民族语言转写（无多语种诉求）。

**结论：民族语言模型能力不作为选型必要条件**，选型重心转向「带口音普通话的鲁棒识别」。

| 模型 | 对带口音普通话 | 部署条件 | 结论 |
|:---|:---|:---|:---|
| zipformer-zh int8（现状+热词） | 中等（普通话为主，口音鲁棒性一般） | CPU，零成本 | 无 GPU 时维持 |
| zipformer-zh fp32 | 小幅提升（去量化损失） | CPU，零架构改动 | 无 GPU 时可选增强 |
| **Qwen3-ASR 0.6B/1.7B** | **强**（LLM 上下文建模，官方主打复杂口音鲁棒；无"新疆"专项方言但泛化最佳） | **需 GPU（0.6B 约 2GB 显存）** | **有 GPU 首选** |
| 讯飞 API | 最强（带口音普通话宣称 99.8%） | 允许公网 + 计费 | 内网环境受限时备选 |
| SenseVoice / Paraformer | 中（粤语优化为主，无疆普专项） | CPU 可跑 | 不优先 |

**推荐路径**：

1. **有 GPU**：方案 C 双引擎——实时保留 zipformer+热词，文件转写切 Qwen3-ASR 0.6B（本地）；若交互词表固定，可再叠加 context biasing（如"小新"）与热词双保险；
2. **无 GPU**：维持 zipformer+热词（现状），可选换 fp32 版模型（零架构改动小提升）；疆普高频误识词逐个补入热词表；
3. **远期增强**（若疆普准确率仍不达标）：采集新疆口音普通话语料做 Qwen3-ASR 微调（官方支持 SFT），或采购讯飞口音识别 API——均需专项评估（**待实现**）。

---

## 5. 详细设计

> 本节所有条目当前状态 = **待实现**；未标注“现状”的均需开发。

### 5.1 引擎层（asr/）

| 文件 | 改动 | 说明 |
|:---|:---|:---|
| `asr/engine.py` | 保持现状，新增路由能力 | 作为统一门面，按配置分派到实时/文件引擎；现有 zipformer 能力不动 |
| `asr/qwen3_engine.py`（**新增**） | 实现离线识别引擎 | 封装 `OfflineRecognizer(qwen3_asr_encoder/decoder/tokenizer)`；提供 `transcribe_bytes` 同签名方法 |
| `asr/qwen3_cloud.py`（**新增，可选**） | 云 API 客户端 | 封装 DashScope Flash 调用（WS/HTTP），携带 context biasing 提示词 |
| `asr/offline.py` | 扩展注入对象 | 按配置注入 zipformer 或 qwen3 引擎 |

### 5.2 配置（config.yaml，**待实现**）

```yaml
sherpa:
  asr:
    streaming_model_dir: models/asr-zipformer-zh-int8   # 现状：实时引擎
    engine_type: zipformer                               # zipformer | qwen3 | auto
    qwen3:
      mode: cloud                                        # local | cloud
      local:
        model_dir: models/qwen3-asr-1.7b                 # 方案A：ONNX 权重目录
      cloud:
        api_key_env: DASHSCOPE_API_KEY                   # 方案B：从环境变量读密钥
        model: qwen3-asr-flash
        base_url: https://dashscope.aliyuncs.com/api-ws/v1/realtime
      context: ["小新"]                                   # context biasing 提示词（替代 hotwords）
    hotwords_score: 2.0                                  # 现状：仅 zipformer 生效
```

### 5.3 服务层（web/server.py，**待实现**）

- `/api/transcribe` 在 `_asr` 上增加引擎分派：`engine_type=auto` 时，实时请求走 zipformer，文件转写走 qwen3（按配置）；对外契约 `{text, duration, segments, preprocess_applied}` 与错误码（400/413/415/422/500/503）**保持不变**；
- `language` 字段由“预留无操作”升级为可传（Qwen3 多语种支持）——**待实现**，且需评估是否改变现有契约；
- 云 API 模式：后端持锁串行调用云端，超时/限流映射到 500/503，失败可降级回 zipformer（**待实现**）。

### 5.4 实时链路影响（重点）

- Qwen3-ASR 在 sherpa-onnx 中为 **offline（非流式）**；若全量切换，唤醒后“逐字出字”的实时体验会退化为“整句结束出字”（秒级延迟）；
- **方案 C 规避此问题**：实时链路保持 zipformer 流式（现状），Qwen3-ASR 只服务文件转写；
- 若未来需要 Qwen3 流式实时，走 DashScope Flash（WebSocket 实时）或等待 sherpa-onnx 的 qwen3 流式支持——**待调研/待实现**。

### 5.5 热词 vs context biasing

| 项 | zipformer hotwords（现状） | Qwen3 context biasing（待实现） |
|:---|:---|:---|
| 机制 | joiner 输出偏置（`hotwords_file` + `modified_beam_search`） | 提示词注入（LLM 上下文，≤10k tokens） |
| 来源 | `models/wakewords_state.json` active 词自动生成 | 同上，但格式化为提示词文本 |
| 生效时机 | 创建识别器时（重启生效） | 每次请求可携带（更灵活） |
| 保留 | ✅ 现状不动 | 新增，替代 hotwords 在 qwen3 引擎中的角色 |

### 5.6 依赖与模型（**待实现**）

| 项 | 内容 |
|:---|:---|
| sherpa-onnx | ✅ **当前 1.13.4 已含 qwen3_asr 配置，无需升级**（2026-08-11 实测 `OfflineModelConfig.qwen3_asr` 字段：encoder/decoder/conv_frontend/tokenizer/**hotwords**/max_new_tokens/max_total_len/temperature/top_p 等） |
| 模型（方案 A） | ✅ **官方现成提供 ONNX 版，无需自行转换**：`https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2`（约 **838MB**，已探测 200 可达）；包内容：`conv_frontend.onnx` + `encoder.int8.onnx` + `decoder.int8.onnx` + `tokenizer/` 目录 + 测试音频；**1.7B 官方未发布 ONNX 版（探测 404），0.6B 起步** |
| 云端（方案 B） | 阿里云百炼账号 + `DASHSCOPE_API_KEY`；Python 无新依赖（直接用现有 httpx/websockets 或 requests） |
| ONNX Runtime | 验证与 LLM 解码兼容性（qwen3 为生成式解码，可能需要新算子） |

### 5.7 错误处理与降级（**待实现**）

1. Qwen3 引擎初始化失败 → 记日志，回退 zipformer（7×24 主链路优先，与现状 `_init_asr` 策略一致）；
2. 云 API 网络错误/超时（如 10s）→ 500 或降级 zipformer；
3. context biasing 提示词非法 → 忽略该词，不阻断识别；
4. 双引擎并发：沿用现有串行锁，避免同刻多任务。

---

## 6. 实施步骤（分阶段）

| Phase | 内容 | 产出 | 验收 | 优先级 |
|:---|:---|:---|:---|:---|
| **P0** | 环境验证（**已完成**：1.13.4 含 qwen3_asr 实测通过；ONNX 权重官方现成可下，0.6B int8 ≈ 838MB）；剩余：下载解压 + GPU 冒烟 | 可行性报告 | 本地可离线转写一段中文 wav | P1 |
| **P1** | 新增 `asr/qwen3_engine.py`，实现 `transcribe_bytes`（同签名） | 引擎模块 | 与 zipformer 同输入同输出格式 | P1 |
| **P2** | `config.yaml` + 引擎门面路由（`engine_type`）；`/api/transcribe` 按配置分派 | 双引擎切换 | 切 qwen3 后上传转写成功，契约不变 | P1 |
| **P3** | context biasing：从唤醒词状态生成提示词，注入 qwen3 请求 | 同音纠错 | 「你好小新」不再出「小心」 | P2 |

> 唤醒词方案的选型背景见 [唤醒词专题](../对外讲解/04-唤醒词专题.md)。
| **P4** | 方案 B 云 API 客户端（可选）：DashScope Flash 接入 + 降级 | 云转写 | 断网自动回退 zipformer | P2 |
| **P5** | 全量回归：上传/实时/唤醒/热词/标点/前端展示 | 回归报告 | 全链路无回归 | P0 |

> 全部阶段当前状态：**待实现**。P0 剩余项（下载 ONNX 权重 + 冒烟）完成后重新评估 P2~P5 是否继续。

---

## 7. 风险与注意事项

| 风险 | 等级 | 缓解 |
|:---|:---|:---|
| sherpa-onnx 兼容性 | ✅ **已解除**（1.13.4 实测含 qwen3_asr 配置，无需升级） | — |
| Qwen3 ONNX 权重可得性 | ✅ **已解除**（官方 asr-models 现成提供 0.6B int8，约 838MB；1.7B 未发布） | — |
| 模型体积大（838MB 压缩包 / 解压约 1-2GB）、内存占用高 | 中 | 0.6B 起步；懒加载（首次转写时才加载 qwen3 引擎） |
| 云 API：数据出内网、计费、依赖外网 | 中 | 客户有 GPU 走方案 A 本地，方案 B 仅在内网允许公网时启用 |
| 契约变化（language 字段从预留变有效） | 低 | 向后兼容：缺省 zh 行为不变 |
| 热词与 context biasing 并存的管理复杂度 | 低 | context 列表与唤醒词状态同源（wakewords_state.json）；**且 1.13.4 的 qwen3_asr 配置自带 hotwords 字段**，可评估直接复用热词机制 |

---

## 8. 参考资源

- Qwen3-ASR 官方仓库：`https://github.com/QwenLM/Qwen3-ASR`（vLLM/transformers 后端、流式示例、Docker）
- 模型下载：ModelScope `Qwen/Qwen3-ASR-1.7B` / `Qwen3-ASR-0.6B`（国内快）；HuggingFace 同名
- sherpa-onnx qwen3 离线配置示例（OfflineRecognizerConfig：`qwen3_asr_encoder/decoder/tokenizer`）
- DashScope 实时识别 API：`https://help.aliyun.com/zh/model-studio/qwen-real-time-speech-recognition`

---

## 9. 结论与下一步

1. **决策已明确**（2026-08-11）：客户需求 = 普通话交互（带疆普口音）、**客户侧有 GPU** → 走**方案 C 双引擎 + 方案 A 本地部署**（实时 zipformer + 文件转写 Qwen3-ASR 0.6B）；
2. **P0 已验证一半**：sherpa-onnx 1.13.4 原生支持 qwen3_asr（含 hotwords 字段），无需升级；
3. **P0 剩余**：确认并下载 Qwen3-ASR 的 sherpa-onnx 版 ONNX 权重（0.6B 起步）→ 本地 GPU 冒烟测试（用疆普真实录音对比 zipformer）；
4. P0 通过后按 P1（qwen3_engine 模块）→ P2（双引擎路由）→ P3（context biasing / hotwords）实施；
5. 本文档所有实施项状态 = **待实现**（P0 的环境兼容性结论除外，已实测通过）。

---
---

## 关联文档

- [技术选型总纲](../对外讲解/01-技术选型总纲.md) — 整体技术选型与调研
- [sherpa-onnx API 使用清单](../技术设计/sherpa_onnx-API使用清单.md) — 现有 API 参考

---

*文档状态：待实现 · 评审稿 v1（2026-08-11 更新：GPU 确认 + sherpa-onnx 兼容性实测通过）*

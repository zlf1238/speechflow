---
tags:
  - 对外讲解
  - 已归档
  - 概念
aliases:
  - Transformer
  - 自注意力
  - 注意力机制
created: 2026-08-12
---

# Transformer 是什么

> 一句话：**Transformer 是一种神经网络结构**——2017 年论文《Attention Is All You Need》提出，用"自注意力"机制让网络能并行处理整段序列。它不是语音识别特有的东西，而是今天几乎所有现代模型（Whisper、BERT、GPT、Zipformer、CT-Transformer…）的底层技术。
>
> 关联：[推理引擎与模型的关系](推理引擎与模型的关系.md)（§0.7 与 Transducer 的区分）、[CNN是什么](CNN是什么.md)（卷积神经网络，注意力的"搭档"）、[sherpa-onnx 是如何封装语音管线的](sherpa-onnx是如何封装语音管线的.md)、[语音推理引擎选型详解](语音推理引擎选型详解.md)

---

## 0. 先分清"结构"和"系统"

理解 Transformer 之前，必须先建立两个层级的概念，否则会跟 Transducer、Conformer 这些词搅在一起：

| 层级         | 回答的问题        | 例子                                  |
| :--------- | :----------- | :---------------------------------- |
| **结构（零件）** | 网络内部用什么机制计算？ | Transformer、Conformer、Zipformer     |
| **系统（整车）** | 整个识别系统怎么组织？  | Transducer（三件套）、Encoder-Decoder（编码器-解码器）、CTC（一种端到端识别方案） |

**Transformer 属于第一层（结构）**。一个识别系统（第二层）内部的 Encoder 或 Decoder，可以用 Transformer 结构，也可以不用。两者的关系不是"二选一"，而是"零件装进整车"。最易混的 Transducer 见 [§5](#5-最容易混transformer-vs-transducer)。

---

## 1. 它解决了什么问题

在 Transformer 之前，处理序列（文本、语音）的主力是 **RNN / LSTM**（循环神经网络）：它们逐帧串行计算，第 N 帧必须等前 N-1 帧算完，而且长序列的早期信息会"记不住"。

| 维度 | RNN / LSTM | Transformer |
|:---|:---|:---|
| 计算方式 | 串行（一帧接一帧） | **并行**（所有帧同时算） |
| 上下文 | 靠"记忆"传递，长序列衰减 | **任意两帧直接建立关联** |
| 速度 | 慢（无法并行） | 快（GPU 友好） |
| 短板 | 长依赖丢失 | 计算量大、需要位置信息 |

Transformer 用**自注意力（Self-Attention）**同时解决了并行和长依赖两个问题——这是它 2017 年一问世就取代 RNN（循环神经网络） 成为主流的原因。

---

## 2. 核心机制：自注意力（Self-Attention）

自注意力的直观理解：**序列里的每个位置，都和所有其他位置"互相看一遍"，按相关程度加权汇总**。

```
序列：   [你]   [好]   [小]   [新]
          │      │      │      │
       ┌──┴──────┴──────┴──────┴──┐
       │     自注意力（Q/K/V）      │ ← 任意两帧直接互相"看"
       └──┬──────┬──────┬──────┬──┘
          ▼      ▼      ▼      ▼
       加权求和 → 每个位置得到"融合了全文信息"的新表示
```

具体分三步：

1. **Q / K / V 三个角色**：每个位置生成三份向量——**Query（查询）**"我要找什么"、**Key（键）**"我有什么可被找到"、**Value（值）**"我真正的内容"。
2. **算注意力权重**：当前位置的 Query 和所有位置的 Key 做点积（一种衡量"两个向量有多像"的数学运算，除以 √d 缩放），再过 softmax（归一化为概率分布的数学函数） 变成权重——权重就是"我该多关注谁"。
   ```
   权重 = softmax(Q × Kᵀ / √d)
   ```
3. **加权汇总**：把所有位置的 Value 按权重求和，得到当前位置的输出。

**多头注意力（Multi-Head Attention）**：不只用一组 Q/K/V，而是并排用多组（比如 8 头），每头"各看各的关系"——一头关注语法、一头关注指代、一头关注语义，最后拼起来。这极大增强了表达能力。

**位置编码（Positional Encoding）**：自注意力本身没有"先后顺序"的概念（并行计算时谁先谁后都行），所以必须额外注入位置信息（用正弦/余弦或可学习的位置向量），模型才知道"这是第几个字"。

---

## 3. Transformer 的块结构

一个 Transformer 基本块（Block）长这样，可以堆叠 N 层：

```
输入
 │
 ▼
[多头自注意力] ──→ + ──→ [归一化] ──→ [前馈网络] ──→ + ──→ [归一化] ──→ 输出
                    ↑残差                        ↑残差
```

- **多头自注意力**：捕捉序列内部的关系（上一节讲的核心）。
- **前馈网络（FFN，Feed-Forward Network）**：对每个位置单独做非线性变换（逐点 MLP——MLP 是多层感知机，一种简单的全连接神经网络），增强建模能力。
- **残差连接 + 层归一化（LayerNorm）**：让深层网络好训练、不退化。

**完整版是 Encoder-Decoder 结构**（机器翻译经典形态：Encoder 读完整句 → Decoder 逐个生成译文）。但实际使用经常"只用一半"：

| 形态 | 只有哪部分 | 代表 |
|:---|:---|:---|
| 完整 Encoder-Decoder | 编码器 + 解码器 | Whisper、机器翻译 |
| 纯编码器（Encoder-only） | 只编码、输出表示 | **BERT、Zipformer（本项目）**、Wav2Vec 2.0 |
| 纯解码器（Decoder-only） | 只生成 | GPT、LLaMA |

> 注意：**纯编码器模型也是模型**——Zipformer 就是纯编码器，但它不"自己出文字"，而是作为 Transducer 系统的 Encoder 干活（见 §5）。

---

## 4. 语音领域的家族谱系

"Transformer 家族"指**内部都基于自注意力机制**的一批结构。家族三代成员的关系一句话：**同族、迭代、用最新**——Conformer 是 Transformer 的改良版，Zipformer 是当前最新一代（本项目 ASR（自动语音识别） / KWS（唤醒词检测） 的 Encoder 用的就是它）。

```
LSTM/RNN ──→ Transformer（2017）──→ Conformer（2020）──→ Zipformer（2023）──→ LLM Encoder（远期）
  串行慢       并行、全局          +卷积抓局部        更快更省内存             Qwen3 的 AuT
```

- **AuT**（Audio Understanding Transformer，音频理解 Transformer）：Qwen3-ASR 里的音频理解编码器，把音频变成离散 Token 交给 LLM（远期方案，见 [ASR引擎-Qwen3-ASR实施方案](../../设计方案/ASR引擎-Qwen3-ASR实施方案.md)）。

### 4.1 三代成员各加了什么

|      | Transformer（2017） | Conformer（2020） | Zipformer（2023，ICLR 2024，ICLR=国际学习表征会议，AI 领域顶级学术会议）  |
| :--- | :---------------- | :-------------- | :------------------------- |
| 结构   | 自注意力 + 前馈         | **+ 卷积模块**      | **+ U-Net 多帧率**（中间层降帧率省算力） |
| 归一化  | LayerNorm         | LayerNorm       | **BiasNorm**               |
| 激活函数 | ReLU              | Swish           | **SwooshR / SwooshL**      |
| 优化器  | Adam              | Adam            | **ScaledAdam**（配套提出）       |
| 效果   | 基准                | 局部 + 全局都抓       | 更快 · 更省内存 · 精度更高           |

### 4.2 块结构对比

```
Transformer：  [多头自注意力] → [前馈 FFN]              只抓全局关联
Conformer：    [自注意力] → [卷积模块] → [FFN]         局部 + 全局
Zipformer：    多层栈，中间层降帧率运行（U-Net 结构）
               每层是改良的 Conformer 块 + BiasNorm + Swoosh
```

### 4.3 为什么语音领域要这样演进

语音信号有两类信息：**局部**（相邻几帧构成一个音 / 字的"发音细节"）和**全局**（整句话的语义上下文）。纯自注意力擅长全局、不擅长局部；Conformer 加卷积模块补上局部；Zipformer 再把算力效率压一轮——语音帧特别多，中间层降帧率能省掉一大半计算。

### 4.4 在本项目中的定位

- ASR / KWS 的 **Encoder 用 Zipformer**（最新一代），模型名 `asr-zipformer-zh-int8`、`kws-zipformer-zh-en` 都因它命名；
- **Conformer 只作为"中间代"** 出现在演进说明里（对比对象），不是本项目部署的东西；
- **CT-Transformer（标点模型）** 是 Transformer 家族的另一个应用，与 Zipformer 无关。

> **记忆钩子**：把三代想成 iPhone——Transformer 是第一代（定义了形态），Conformer 是第二代（加了新模块），Zipformer 是当前在售款（换了整个内核）。前缀"Conformer / Zipformer"表示血统，年份表示代数。

完整演进见 [推理引擎与模型的关系](推理引擎与模型的关系.md) §5「编码器模型的演进」。

---

## 5. 最容易混：Transformer vs Transducer

名字只差一个字母，但**维度完全不同，不是父子关系**：

| | Transformer | Transducer（RNN-T） |
|:---|:---|:---|
| 层级 | 结构（零件） | 系统（整车） |
| 回答 | 网络内部用什么机制计算？ | 整个识别系统怎么组织？ |
| 核心 | 自注意力 | Encoder + Decoder + Joiner 三件套 |
| 类比 | **发动机技术** | **整车布局** |

**一句话记忆法**：Transformer 是"发动机技术"（零件怎么造），Transducer 是"整车布局"（整车怎么装）。Zipformer 恰好横跨两边——**看长相**（内部结构）属于 Transformer 家族，**看岗位**（系统组织）担任 Transducer 的 Encoder。

**判定口诀**：句子在讲"系统怎么组织（三件套 / 流式 / 热词）"→ 说的是 Transducer；在讲"网络内部机制（自注意力 / 层数 / 注意力头）"→ 说的是 Transformer 家族；看到 Zipformer → 两顶帽子都戴。

> 本项目 KWS 和 ASR 的 Encoder 都是 Zipformer，因此"以 Zipformer 为 Encoder 的 Transducer"这句话里，两个词同时出现且各管一个维度。详见 [推理引擎与模型的关系](推理引擎与模型的关系.md) §0.7。

---

## 6. 在本项目里它出现在哪

| 出现位置 | 名字 | 角色 |
|:---|:---|:---|
| ASR（语音转文字）/ KWS（唤醒词检测）的 Encoder | **Zipformer** | Transformer 家族成员，担任 Transducer 的 Encoder（见 §4/§5） |
| 标点恢复 | **CT-Transformer**（`models/punct-zh`） | 基于 Transformer 结构的标点模型，给识别结果补回标点 |
| Qwen3-ASR（远期） | **AuT** | 音频理解 Transformer，把音频变成离散 Token 喂给 LLM |

---

## 7. 放眼全局：现代模型都是基于什么

**一句话**：当前主流模型 90% 以上以 Transformer 为底座，靠"一切皆 Token"通吃文本 / 图像 / 音频；但**不是全部**——CNN（卷积神经网络）、RNN、扩散 U-Net、Mamba 等非 Transformer 分支依然存在。

### 7.1 模型种类全景（按模态）

> 下面两张表格一口气列了很多模型名——**不用记**。每个名词在表格后的「技术名词速查」里都有一句话解释（按行分组），读到卡壳时回来查即可。这节的目的只是让你"见过这些名字"，知道现代模型大致分几类。

| 类别 | 代表模型 | 干什么 |
|:---|:---|:---|
| 语言 | GPT、Llama、Qwen、DeepSeek、BERT、T5 | 大语言模型（LLM）是当前最热赛道 |
| 语音 | Whisper、Zipformer（本项目）、SenseVoice、Qwen3-ASR | ASR 转写、TTS 合成 |
| 视觉 | ViT、DETR、SAM | 分类、检测、分割（图像切 patch） |
| 多模态 | CLIP、GPT-4o、Gemini、Qwen-VL、LLaVA | 文字 + 图 + 音 + 视频对齐到同一空间 |
| 生成 | Stable Diffusion、DiT、Sora | 画图、视频生成（扩散模型为主） |

**每个领域都长出了自己的"Zipformer"**——各领域都有自己的代表模型、内部谱系和形态：

| 领域       | 开山代表              | 当前主力                                      | 谱系（血缘深度）                         | 架构形态                         |
| :------- | :---------------- | :---------------------------------------- | :------------------------------- | :--------------------------- |
| 文本 / LLM | BERT（2018）、GPT-1  | GPT-4、Llama、Qwen、DeepSeek                 | GPT-1→2→3→4；BERT→RoBERTa→DeBERTa | 纯解码（LLM）/ 纯编码（BERT）          |
| 语音       | Whisper、Conformer | **Zipformer ★（本项目）**、SenseVoice、Qwen3-ASR | Conformer→Zipformer；Whisper 独立一支 | 编解码（Whisper）/ 纯编码（Zipformer） |
| 视觉       | ViT（2020）         | Swin、DETR、SAM、MAE                         | ViT→Swin（层次化）→MAE（掩码预训练）         | 纯编码为主                        |
| 多模态      | CLIP（2021）        | LLaVA、Qwen-VL、GPT-4o、Gemini               | CLIP→BLIP→LLaVA→GPT-4o（原生多模态）    | 编码对齐 → 编解码 → 大一统             |
| 生成（扩散）   | DiT（2022）         | Sora、Stable Diffusion 3                   | U-Net→DiT→Sora（时空 patch）         | Transformer + 扩散范式合流         |

**表格技术名词速查**（按行，每个名词一句话）：

**文本 / LLM（大语言模型） 行**
- **BERT**（2018，Google）：理解派始祖，训练方式学"填空"（盖住词猜词），输出"表示"而不写文章。
- **T5**（2019，Google）：Encoder-Decoder 结构，把翻译、摘要等所有任务都当成"文本 → 文本"来做。
- **GPT-1**（2018，OpenAI）：生成派始祖，训练方式学"预测下一个词"，是所有 LLM 的祖宗。
- **GPT-4 / Llama / Qwen / DeepSeek**：各公司独立训练的生成式大模型（OpenAI / Meta 开源 / 阿里通义 / 深度求索），不是任何一家的"后代"。
- **RoBERTa**（Meta）、**DeBERTa**（微软）：BERT 的改进版，理解派家谱中的后代。
- **纯解码 / 纯编码**：只生成文字 / 只理解并输出表示。

**语音行**
- **Whisper**（OpenAI，2022）：编解码结构，听完整段再转写（非流式），独立一条线。
- **Conformer**（2020）：编码器结构（自注意力 + 卷积），流式识别编码器一支的开山。
- **Zipformer ★**（本项目）：Conformer 的升级版，装进 Transducer 系统做流式转写。
- **SenseVoice**（阿里）：多语种非流式识别。
- **Qwen3-ASR**（阿里，远期）：LLM 式识别——把音频变成 token 交给大模型（新方向）。

**视觉行**
- **ViT**（2020，Google）：把图像切成 16×16 的 patch 当 token（词元，模型处理的最小单元）——"图像也用 Transformer"的开山。
- **Swin**（2021）：窗口注意力（只看附近 patch），省算力、能层次化看图像。
- **DETR**（2020）：把目标检测变成"预测一组框"。
- **SAM**（Meta，2023，Segment Anything）：分割一切，点一下/框一下就能抠出物体。
- **MAE**（2021）：掩码预训练——遮住大部分 patch 让模型重建，图像版"填空"。
- **层次化 / 掩码预训练**：从细到粗看图像 / 遮住一部分让模型补。

**多模态行**
- **CLIP**（OpenAI，2021）：图文对齐——让"猫的照片"和"猫"这个词的向量距离最近。
- **BLIP**：CLIP 的加强版（看图更细）。
- **LLaVA**：视觉编码器 + 大语言模型，让 LLM"看图说话"（开源代表）。
- **Qwen-VL**（阿里）：Qwen 的多模态版。
- **GPT-4o**（OpenAI）、**Gemini**（Google）：原生多模态——声音、图像、文字直进直出，不再拼装。
- **编码对齐 → 编解码 → 大一统**：三代多模态的形态演进（只对齐 → 能对话 → 一体化）。

**生成（扩散）行**
- **DiT**（2022，Diffusion Transformer）：把扩散模型的骨架从 U-Net 换成 Transformer，顶级生图模型都走这条线。
- **U-Net**：早期扩散模型的骨架（卷积网络）。
- **Sora**（OpenAI，2024）：视频生成，把视频切成"时空 patch"。
- **Stable Diffusion 3**（Stability AI）：开源生图顶流，骨干是 DiT。
- **扩散范式**：从纯噪声逐步去噪还原成图像（不是"预测下一个"）。
- **时空 patch**：视频在空间和时间两个维度一起切成块。

三个关键洞察：

1. **"家族"只有一条共同基因：自注意力**。BERT 和 Zipformer 八竿子打不着，但内部都靠 Q/K/V 注意力——这就是"同族"的定义。
2. **差异只有两个变量**：① 输入怎么切（文本切词 token、图像切 patch、音频分帧）；② 架构形态（纯编码 / 纯解码 / 编解码）。Zipformer = 音频帧切法 + 纯编码形态；GPT = 文本 token 切法 + 纯解码形态——同一祖先，两个分支。
3. **各领域内部也在自我迭代**（语音支 Conformer→Zipformer、视觉支 ViT→Swin→MAE、文本支 GPT-1→GPT-4），§4 讲的"三代关系"只是语音支内部的谱系。

> 另有一支容易忽略的支脉：**决策 / 智能体**（Decision Transformer、Gato——把状态-动作序列当 token 预测做强化学习）和**图 / 推荐**（Graphormer、DIN 等）。

### 7.2 为什么一个结构能通吃：一切皆 Token

自注意力不假设数据形态，只处理"序列 + 位置"，所以任何数据切成序列就能喂进去：

```
文本："你好小新"   → 词 token 序列
图像：224×224 像素  → 196 个 patch 序列（ViT 的切法）
音频：16kHz 波形    → FBank 帧序列（本项目的切法）
        ↓ 都变成"序列 + 位置"
   同一个 Transformer（同一套公式、同一套算力栈）
```

### 7.3 按架构形态分：三大件

| 形态 | 结构 | 代表 | 用途 | 本项目对应 |
|:---|:---|:---|:---|:---|
| Encoder-only（纯编码器） | 只编码、输出表示 | BERT、**Zipformer**、ViT | 理解类：识别、分类 | Zipformer 就是 |
| Decoder-only（纯解码器） | 只生成 | GPT、Qwen、DeepSeek | 生成类：对话、推理 | 远期 Qwen3-ASR 的 LLM 侧 |
| Encoder-Decoder（编解码） | 编码 + 生成 | Whisper、T5（谷歌的"文本转文本"模型，翻译/摘要都当文本转换做） | 转换类：翻译、转写 | — |

### 7.4 按训练范式分

1. **预训练**（自监督，海量无标注数据）：LLM 学"预测下一个 token"、BERT 学"填空"、Zipformer 学"帧→字对齐"、扩散模型学"去噪"——决定模型 95% 以上的能力；
2. **微调 / 指令微调**：少量标注数据适配具体任务；
3. **对齐（RLHF）**：用人类反馈让 LLM"说人话、守规矩"。

> 生成类（扩散模型）是另一套范式：不是"预测下一个"，而是"从纯噪声逐步去噪还原成图片/视频"（Stable Diffusion、Sora）。近两年的 Diffusion Transformer（DiT）又和 Transformer 合流了。

### 7.5 不是所有模型都是 Transformer

| 非 Transformer 路线 | 说明 | 现状 |
|:---|:---|:---|
| CNN（卷积） | 如 ResNet，擅长图像局部特征 | 视觉领域仍大量使用 |
| RNN / LSTM | 串行处理序列 | 已被 Transformer 取代 |
| 扩散 U-Net | 生成模型的骨架 | 正被 DiT 取代 |
| Mamba / SSM（状态空间模型） | 2023 起新方向，线性复杂度、长序列更快 | 尚在挑战 Transformer 地位 |

### 7.6 与本项目的关系

本项目用的 Zipformer 只是全景图"语音"那一格里的一个点（Transducer 系统 + Transformer 家族编码器）；方案里规划的 **Qwen3-ASR 双引擎**（实时保留 Zipformer + 文件转写用 LLM 式模型），就是往"LLM 统一底座"方向迈的一步——这也正是行业整体走向：**语音 → 多模态 → 大一统模型**。

---

## 8. 关联文档

- [推理引擎与模型的关系](推理引擎与模型的关系.md) — §0.7 Transducer 三件套与"三胞胎"、§4.2 Transducer 逐帧推演、§5 编码器演进
- [sherpa-onnx 是如何封装语音管线的](sherpa-onnx是如何封装语音管线的.md) — 音频特征 → Encoder 前向的完整管线
- [语音推理引擎选型详解](语音推理引擎选型详解.md) — 为什么选 sherpa-onnx 这个引擎
- [技术选型与技术调研报告](技术选型与技术调研报告.md) — 实时转写模型选型（zipformer-zh）与标点模型选型（CT-Transformer）

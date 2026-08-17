---
tags:
  - 对外讲解
  - 已归档
  - 技术设计
aliases:
  - sherpa-onnx 内部机制
  - sherpa-onnx 管线
created: 2026-08-12
---

# sherpa-onnx 是如何封装语音管线的

> 本文回答一个问题：选型文档里说"sherpa-onnx 帮你把加载模型、喂帧、取结果全包了"——到底包了什么？如果不用 sherpa-onnx、直接拿 ONNX Runtime 裸用，你需要自己写多少代码？
> 关联文档：[语音推理引擎选型详解](语音推理引擎选型详解.md)、[sherpa-onnx API 使用清单](../../技术设计/sherpa_onnx-API使用清单.md)

---

## 0. 一句话说清 sherpa-onnx 的定位

```
裸 ONNX Runtime：给你一个"加载 ONNX 文件、喂张量、取张量"的能力
                 没告诉你什么是语音帧、什么是流式解码、什么是热词

sherpa-onnx：     在 ONNX Runtime 之上加了完整的语音业务层
                 你只传 PCM 音频 → 内部自动 FBank → 编码 → 解码 → 出文字
                 你不需要知道 ONNX Runtime 怎么调
```

**相当于**：ONNX Runtime 是发动机裸机（能转但不知道怎么装在车上），sherpa-onnx 是整车（踩油门就走）。

**sherpa-onnx 和 Transducer 的关系**：经常有人把两者混为一谈，实际上是**引擎 vs 架构**：

```
sherpa-onnx（推理引擎——"汽车工厂"）
├── 支持 Transducer 架构     → OnlineRecognizer.from_transducer（本项目主力）
├── 支持 CTC 架构            → OnlineRecognizer.from_pretrained_ctc
├── 支持 Encoder-Decoder     → OfflineRecognizer（Whisper、SenseVoice、Paraformer）
├── 支持 LLM 架构            → OfflineRecognizer（Qwen3-ASR，1.13.4 新增）
└── 支持标点 / TTS / VAD 等  →（本项目部分使用）
```

Transducer 是 sherpa-onnx 支持的多种架构之一，不是 sherpa-onnx 的全部。本项目选了这个工厂的 Transducer 产线，因为它能满足"流式 + 热词 + CPU（中央处理器） 实时"三个核心需求。

---

## 1. accept_waveform → decode_stream → get_result 的内部全流程

这是 sherpa-onnx 流式 ASR（自动语音识别） 的核心三步骤。本项目的代码调用模式如下：

```python
stream = recognizer.create_stream()                          # 创建独立流
for audio_chunk in microphone:
    stream.accept_waveform(16000, samples)                   # 喂 PCM
    while recognizer.is_ready(stream):                       # 检查是否有足够帧
        recognizer.decode_stream(stream)                     # 解码一帧
    text = recognizer.get_result(stream)                     # 取当前结果
```

下面逐步骤拆解 sherpa-onnx 在内部做了什么。

### 步骤 1：`accept_waveform(16000, samples)` —— 特征提取

用户传进来的是原始 PCM（脉冲编码调制） 音频（PCM 即脉冲编码调制——麦克风录到的原始音频数字，这里指 float32 采样点，范围 [-1, 1]，也就是一串表示声音振幅的数字）。sherpa-onnx 内部自动完成整个 7 步声学特征提取管线。以下用本项目实际参数（16kHz 采样率）逐步拆解：

**① 预加重 —— "把被嘴唇削弱的高频补回来"**

人说话时嘴唇对高频有衰减（像隔了一层布），预加重公式 `新值 = 当前值 - 0.97 × 上一个值` 把高频相对放大，让"f""s"这类高频辅音不被淹没。

```
原始：      [ 0.01,  0.03,   0.02,  0.05, ... ]
预加重后：  [ 0.01,  0.0203, -0.0091, 0.0306, ... ]
                      ↑ = 0.03 - 0.97×0.01
```

**② 分帧 —— "把连续流切成小切片"**

为什么要切？**电脑没法一次"看"完一整段声音。** 1 秒 = 16000 个采样点，挤在一起只能看到"振幅忽大忽小"，分不清是哪个音。而且声音有个特性叫**短时平稳**：发音时嘴唇、舌头一直在动，声音的频率结构每时每刻在变，但在**极短时间（10~30ms）内**发音器官基本没动，这段声音可以看作"暂时稳定"的——所以切成 25ms 的小段，每段是一个可分析的"稳定状态"，逐段分析再串起来，就还原了整句话。

- 帧长：25ms = **400 个采样点**（16000 × 0.025）
- 帧移：10ms = **160 个采样点**（16000 × 0.010）

**为什么是 25ms？** 太短（如 5ms）→ 频率分辨率不够，分不清 200Hz 和 210Hz——而分清频率正是识别 f/s 这类高频辅音的关键；太长（如 100ms）→ 段内声音已经明显变化，分析出来是"几种音的混合体"。25ms 是人声"短时平稳"的经验上限，也是语音社区几十年的工程共识。

**为什么帧移 10ms（相邻帧重叠 15ms）？** 如果一帧切完紧挨着下一帧（帧移 = 帧长 = 25ms），两帧边界处特征会突然跳变（声音明明是连续变化的），跨在边界上的音还会漏掉。窗口每 10ms 滑一次、相邻帧重叠，就能：① 不丢信息（任何 25ms 片段都有帧覆盖到）；② 特征随时间**平滑过渡**而不是跳变；③ 每秒 100 帧、每 10ms 一个特征点，能精确定位"哪 10ms 说了'小'字"。

```
帧 0:  [0--------400)     25ms，400 个采样点
帧 1:     [160----560)    和帧 0 重叠 240 个点
帧 2:        [320----720)
...
```

**③ 加窗 —— "消除切口毛刺"**

直接切音频，首尾被生硬截断，FFT 会把这种"截断"误判为高频信号（频谱泄漏）。povey 窗（一种 Hann 窗变体，sherpa-onnx 默认）让首尾慢慢淡出：

```
加窗前：  [0.02,  0.05,  0.08,  0.06,  0.01]
加窗后：  [0.002, 0.025, 0.08,  0.03,  0.001]
           ↑×0.08              ↑×0.5    ↑×0.08
```

**④ FFT（快速傅里叶变换） —— "时域 → 频域"**

400 个"振幅-时间"数字 → 512 点 FFT → 257 个频率 bin（0~8000Hz），每个 bin 告诉你这个频率有多响。到这一步就能区分"这段像 f（高频多）还是像 a（中低频多）"。

```
输入：400 个采样点（时域）
输出：257 个频率 bin（频域）
      bin 0:   0Hz      → 能量 0.002
      bin 1:   31.25Hz  → 能量 0.015
      bin 2:   62.5Hz   → 能量 0.031
      ...
      bin 256: 8000Hz   → 能量 0.001
```

**⑤ Mel 滤波器组 —— "按人耳分辨率重新划分频段"**

人耳对 100→200Hz 敏感，但对 7000→7100Hz 几乎无感。80 个三角形 Mel 滤波器按这个规律分布——就像 80 个半透明的三角形贴纸，贴在 0~8000Hz 的频谱上：

```
低频（0~1000Hz）：三角很窄、密集 → 分辨精细（人耳低频敏感）
频率 0   100   200   300   400   500
      \  /\  /\  /\  /\  /\  /\
       \/  \/  \/  \/  \/  \/

高频（4000~8000Hz）：三角很宽、稀疏 → 分辨粗糙（人耳高频迟钝）
频率    4000       5000       6000      7000    8000
          \        /\         /\         /
           \______/  \_______/  \_______/
```

每个三角形的作用：把三角形范围内所有 FFT bin 的能量**加权求和**，算出一个数——这个数代表"这个频段的整体响度"。80 个三角形 → 80 个数 → 1 帧 FBank（滤波器组特征）。

为什么是三角形而不是矩形？矩形会把频段边界处切得太生硬（频谱泄漏），三角形有重叠、过渡更平滑。为什么低频窄高频宽？模拟人耳的梅尔刻度——人对 100Hz→200Hz 能听出差别，但对 7000Hz→7100Hz 听不出任何区别。

**⑥ 取对数 —— "模拟人耳响度感知"**

人耳对响度不是线性的（声音大 10 倍你只觉得响了 2 倍）。`log()` 模拟这个压缩效应：

```
取对数前：[0.001, 0.5,  100, 0.02]
取对数后：[-6.9,  -0.69, 4.6, -3.9]
```

**⑦ CMVN（倒谱均值方差归一化）—— "消除硬件差异"**

不同麦克风音量不同、房间回声不同。CMVN（倒谱均值方差归一化） 把每帧 80 个数减去历史均值、除以历史标准差——无论用什么设备录，特征都拉到同一个基准（均值≈0、标准差≈1）：

```
归一化前：不同麦克风录同一句话 → 数值漂移很大
归一化后：都变成均值≈0、标准差≈1 → 模型不再被硬件干扰
```

**最终产出**：每 10ms 一帧，每帧 80 个 float32，每秒 100 帧 × 80 维 = 8000 个数送入 encoder（编码器）。这就是 `feature_dim=80` 的来源。

**如果不用 sherpa-onnx**，这些需要自己用 numpy / C++ 实现约 200 行代码，而且参数必须与模型训练时严格一致（FFT 点数、窗函数、Mel 滤波器配置），否则模型精度断崖式下降。

> ⚠️ **别把这 80 维特征导出喂给别的模型**：这套特征带预加重 + 流式 CMVN（倒谱均值方差归一化），是为本项目 Zipformer 的训练配置定制的。Whisper 等模型的前端参数不同（无预加重、用 30 秒整段归一化），直接把这里的特征喂给它，输入分布不匹配，精度会下降。要让别的模型用，必须按它的训练配置**重新**提取特征（如 faster-whisper 自带与 Whisper 训练一致的 log-Mel 前端）。

### 步骤 1.5：特征提取器源码：一套入口、四类实现

上面 7 步是针对本项目的 Zipformer。有人会问：sherpa-onnx 支持 Whisper、Paraformer、SenseVoice 等几十种模型，是不是每种模型都写了一套独立的特征提取代码？

**不是。源码（v1.13.4，`csrc/features.cc`）里是"一个统一入口 + 配置分发到 4 个不同的实现"**：

```cpp
// FeatureExtractor::Impl 构造函数（features.cc）
explicit Impl(const FeatureExtractorConfig &config) : config_(config) {
  if (config_.is_mfcc) {
    InitMfcc();              // → knf::OnlineMfcc（MFCC 特征，老式模型）
  } else if (config_.is_whisper) {
    InitWhisper();           // → knf::OnlineWhisperFbank（Whisper 专用实现）
  } else if (config_.is_t_one) {
    InitRawAudioSamples();   // → knf::OnlineRawAudioSamples（原始波形直入，不做特征）
  } else {
    InitFbank();             // → knf::OnlineFbank（标准 FBank，大部分模型）
  }
}
```

| 内部实现 | 触发开关 | 谁在用 |
|:---|:---|:---|
| `knf::OnlineFbank`（标准 log-Mel FBank） | 默认 | **Zipformer、Paraformer、SenseVoice、CTC 系**等绝大多数模型（本项目走这条） |
| `knf::OnlineWhisperFbank` | `is_whisper=true` | Whisper（独立实现，见下） |
| `knf::OnlineMfcc` | `is_mfcc=true` | 老式 MFCC 模型 |
| `knf::OnlineRawAudioSamples` | `is_t_one=true` | T-One 类（跳过特征提取，直接喂原始波形） |

**同一套实现，靠配置参数区分不同模型**——`FeatureExtractorConfig`（`csrc/features.h`）里的关键字段：

```cpp
int32_t sampling_rate = 16000;    // 采样率（不一致时内部自动重采样）
int32_t feature_dim = 80;         // Mel 滤波器数量 = 特征维度（Whisper=80、Qwen3-ASR=128、Moonshine=40、NeMo 系=23）
float   frame_shift_ms = 10.0f;   // 帧移
float   frame_length_ms = 25.0f;  // 帧长
float   preemph_coeff = 0.97f;    // 预加重系数
std::string window_type = "povey"; // 窗类型（注意：sherpa-onnx 默认是 povey 窗，不是汉明窗）
bool    is_librosa = false;       // librosa 风格开关
std::string nemo_normalize_type;  // NeMo 风格归一化
bool    is_mfcc / is_whisper / is_t_one;  // 三类模式开关
```

**Whisper 是特例**：它有独立的 `OnlineWhisperFbank` 实现（`InitWhisper()` 里强制采样率 16000），且模型加载后还会再调 `NormalizeWhisperFeatures()` 做一次整段归一化——这正是"Whisper 无 CMVN、整段归一化"与"Zipformer 流式 CMVN"差异的源码出处。

> **一句话**：sherpa-onnx 的特征提取 = **1 个入口 + 4 个实现 + 一堆配置参数**。模型之间的差异主要是"走哪个实现 + 填什么参数"，而不是"每个模型重新写一遍"。

### 步骤 2：`decode_stream(stream)` —— 模型推理 + 解码

当特征缓冲区有足够帧（由 `is_ready` 判断），sherpa-onnx 对每一帧执行：

```
当前帧 FBank（80 维向量）
        │
        ▼
┌─ [encoder.onnx] ───────────────────────────┐
│  Zipformer 编码器前向传播                      │
│  输入：FBank 特征 + 之前帧的编码器隐藏状态         │
│  输出：当前帧的声学表示向量 + 更新后的编码器状态     │
└────────────────────────────────────────────┘
        │  声学表示向量
        ▼
┌─ [joiner.onnx] ────────────────────────────┐
│  融合层前向传播                                │
│  输入：编码器输出 + 解码器状态（上一个字是什么）      │
│  输出：词汇表上每个字的概率分布（如 P(心)=0.78）    │
└────────────────────────────────────────────┘
        │  概率分布
        ▼
┌─ [波束搜索解码] ────────────────────────────┐
│  decoding_method=modified_beam_search          │
│  - 维护 N 条候选路径（束宽）                      │
│  - 如果有热词，在 Joiner 输出上额外偏置目标词得分     │
│  - 输出当前最优路径                              │
└────────────────────────────────────────────┘
        │
        ▼
┌─ [decoder.onnx] ───────────────────────────┐
│  更新预测网络状态                               │
│  把"刚刚输出的字"嵌入成向量 → 存为解码器状态         │
│  下次 Joiner 推理时作为"上文提示"输入             │
└────────────────────────────────────────────┘
```

**如果不用 sherpa-onnx**，你需要：
- 手动管理 encoder / joiner / decoder（解码器） 三个 ONNX 模型的输入输出张量
- 自行维护跨帧的编码器隐藏状态（上下文窗口，通常 32-64 帧）
- 从头实现波束搜索算法（500-1500 行 C++）
- 实现热词偏置逻辑（在波束搜索中注入偏置分数）
- 估计合计：1500-2500 行高性能 C++ 代码

**顺便讲清楚"张量"是什么**（上面第一项"手动管理输入输出张量"里的"张量"）：

**张量（Tensor）= 多维数组**，向量、矩阵都是它的特例：

| 名词  | 维度   | 形状写法            | 长什么样         |
| :-- | :--- | :-------------- | :----------- |
| 标量  | 0 维  | `()`            | 1 个数字，如 0.35 |
| 向量  | 1 维  | `[80]`          | 一串数字         |
| 矩阵  | 2 维  | `[100, 80]`     | 一张表格（行 × 列）  |
| 张量  | 3 维+ | `[16, 100, 80]` | 叠起来的表格       |

> **注意"维"字有两个含义**：上表"维度"列说的是**轴的数量**（rank，几层方括号，`[80]` 是 1 维）；而"80 维向量"里的"80 维"说的是**长度**（这个轴上有 80 个数字 / 特征数）。两者都对，但指的不是一回事：`[80]` 是"1 维的数组、长度 80"，不是"80 个方向的数组"。

本项目各环节的真实形状：

| 环节          | 张量形状                       | 说明                     |
| :---------- | :------------------------- | :--------------------- |
| 一帧 FBank    | `[80]`                     | 80 维向量（约 10ms 音频的特征）   |
| 一段音频（100 帧） | `[100, 80]`                | 矩阵：行 = 帧，列 = 特征维       |
| encoder 输入  | `[chunk, 80]` + 隐藏状态       | 帧块 + 上文的编码器状态          |
| joiner 输出   | `[词表大小]`                   | 每个候选字的得分（含空白 ∅）        |
| 多头注意力内部     | `[batch, heads, seq, dim]` | 4 维张量，Transformer 内部才见 |

"手动管理输入输出张量"具体指三件事：
1. **形状要对得上**：喂给 `encoder.onnx` 的帧数 / 维度必须符合模型约定，否则报错或出乱码；
2. **输出的每一维代表什么要自己懂**：Joiner 输出里哪一维是"字"、哪一维是"空白（∅）"，要自己 decode 成文字；
3. **跨帧状态自己存取**：流式 encoder 的隐藏状态（前 32-64 帧的记忆）每次要手动存下、下次传回，丢了识别就连不上。

sherpa-onnx 的 `create_stream / feed_stream / decode_stream` 把这三件事全部封装掉了——这就是它"包了加载模型、喂帧、取结果"的实际含义。

### 步骤 3：`get_result(stream)` —— 取文字

读取当前波束搜索的最优路径 → 将 token ID 序列映射为文字（用 tokens.txt）→ 返回字符串。流式场景下每次返回的是增量结果（新识别出的字追加到之前结果上）。

对于 KWS（唤醒词检测），`get_result` 在命中时返回关键词文本（sherpa-onnx 1.13.4 返回显示名字符串），未命中返回空。关键注意事项：**KWS 的命中结果是瞬时的**——必须在每次 `decode_stream` 之后立即取，否则结果会被下一次解码清空。

---

## 1.5 同一套 API，不同架构：CTC（连接时序分类） vs Transducer

上面以 Transducer 为例讲了三步骤的内部流程。但 sherpa-onnx 也支持 CTC 等其他架构——而且**用户代码的三步骤完全一样**。区别只在构造识别器时指定的架构和模型文件数量。

### CTC 的内部流程（更简单）

CTC 没有 decoder 和 joiner（融合层）——只有一个 encoder 模型文件加一个线性分类层：

```
accept_waveform → FBank  →  encoder.onnx（就这一个文件）→  线性层 → softmax
                                                              ↓
                                                 每帧输出 5000+ 个字的概率
                                                              ↓
                                                     CTC 解码
                                              去掉相邻重复 + 去掉空白(∅)
                                                              ↓
                                                    get_result → 文字
```

CTC 解码的核心逻辑：如果连续多帧输出"你你你好好好∅∅∅小小小∅新新新"，解码后变成"你好小新"（相邻重复合并、空白丢弃）。

### 对比：CTC 与 Transducer 的根本差异

```
CTC：                   Transducer：
audio → encoder → 文字    audio → encoder → joiner → 文字
        （每帧独立）                       decoder（上文）─┘
                                         （上下文感知）
```

CTC 少两个组件，代价是**没有上下文**——每帧独立预测，不知道前面的帧说了什么。"你好"后面更容易出"小心"（高频词）而不是"小新"，因为 encoder 不知道"上文是'你好'"（中文里"你好"后面常跟人名）。

Transducer 用 decoder + joiner 补上了这个短板——能"记住"刚说过的内容，减少同音字错误。这也解释了为什么热词（hotwords，优先识别的词）只在 Transducer 上生效——CTC 没有 Joiner 层，没有地方注入偏置。

### 构造时的区别，使用时的统一

```python
# CTC 识别器（只需一个模型文件）
recognizer = sherpa_onnx.OnlineRecognizer.from_pretrained_ctc(
    model="model.onnx",    # 只有一个文件
    tokens="tokens.txt",
)

# Transducer 识别器（需要三个模型文件）
recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
    encoder="encoder.onnx", decoder="decoder.onnx", joiner="joiner.onnx",
    tokens="tokens.txt",
)

# 之后的使用完全一样——sherpa-onnx 封装了差异：
stream = recognizer.create_stream()
stream.accept_waveform(16000, samples)
while recognizer.is_ready(stream):
    recognizer.decode_stream(stream)
text = recognizer.get_result(stream)
```

这就是 sherpa-onnx 的核心价值——**架构差异被封装在构造时，业务代码零改动。** 今天用 Transducer，明天想试 CTC，只改一行构造代码即可。

每个 stream 是独立的会话实例，内部维护：

| 状态    | 内容               | 作用                                      |
| :---- | :--------------- | :-------------------------------------- |
| 编码器状态 | 前 32-64 帧的隐藏状态向量 | 上下文窗口——让模型"记住"之前的音频                     |
| 解码器状态 | 上一个输出字的嵌入向量      | 让 Joiner 知道"上文是什么"                      |
| 特征缓冲区 | 待处理的 FBank 帧队列   | `accept_waveform` 入队，`decode_stream` 消费 |
| 解码状态  | 当前波束搜索树          | 追踪最优 N 条候选路径                            |

**recognizer 和 stream 的关系**：

```
OnlineRecognizer（1 个实例，全局共享）
    │ 持有三个 ONNX 模型（一份权重，所有 stream 共享）
    │ 不保存任何音频状态
    │
    ├── stream_1（唤醒后的实时转写）
    ├── stream_2（文件上传转写）
    └── stream_3（下一个文件转写）
         ↑ 每个 stream 有自己独立的编码器/解码器状态
```

这就是为什么"增删唤醒词必须整体重建 spotter（关键词检测器）"——spotter（KeywordSpotter）在构造时从 `keywords.txt` 读取关键词列表并编译进 Joiner 的偏置逻辑，所以改词不能只重建 stream。

---

## 3. 热词（hotwords）的内部机制

热词是本项目的核心功能之一——解决"小新/小心"同音字误识。sherpa-onnx 的热词机制发生在 Joiner 输出之后、波束搜索之前（这也解释了为什么"加词不用重训"——偏置发生在推理时，模型权重零改动，机制详解见[为什么新增唤醒词不需要重训](为什么新增唤醒词不需要重训.md)）：

```
Joiner 输出概率分布：  P(心)=0.78, P(新)=0.12
                              │
      ┌───────────────────────┘
      ▼
 波束搜索是否设了 modified_beam_search？
      │
      ├── 否（greedy_search）→ 直接取最大概率 → "小心"
      │
      └── 是 → 检查当前候选路径
                  │
            包含 hotwords_file 里的词（如"小新"）？
                  │
          ┌───────┴───────┐
          ↓ 是              ↓ 否
     logit(新) += hotwords_score(2.0)  不偏置
     （softmax 重归一化后"小新"反超"小心"）→ 输出"小新"
```

**关键约束**：`hotwords_file` 非空时 `decoding_method` 必须为 `modified_beam_search`——如果设为 greedy_search（贪心解码，每步只取概率最大），sherpa-onnx 会直接报错。本项目代码在 `asr/engine.py` 中自动处理了这个切换。

---

## 4. sherpa-onnx vs 裸 ONNX Runtime：工作量对比

如果用裸 ONNX Runtime 自己实现 sherpa-onnx 提供的功能：

| 功能模块             | 需要自己写的代码量        | 涉及技术                           |
| :--------------- | :--------------- | :----------------------------- |
| PCM → FBank 特征提取 | ~200 行 numpy/C++ | 预加重、分帧、FFT、Mel 滤波器组、CMVN       |
| 编码器推理（流式状态管理）    | ~300 行           | ONNX Runtime session 管理、隐藏状态维护 |
| Joiner 融合 + 解码   | ~200 行           | 张量拼接、logits 处理                 |
| 波束搜索解码           | 500-1500 行 C++   | 动态规划、束修剪、分数归一化                 |
| 热词偏置             | ~200 行           | 修改波束搜索逻辑                       |
| token → 文字映射     | ~50 行            | tokens.txt 解析                  |
| 端点检测（VAD）        | ~300 行           | 三规则启发式、空白帧统计                   |
| 关键词检测（KWS）       | ~400 行           | 关键词 token 序列匹配、阈值门控、偏置计算          |
| 标点恢复（punct）      | ~100 行           | [CT-Transformer](Transformer是什么.md) 加载/推理           |
| 多模型文件管理          | ~100 行           | int8/fp32 兼容、形状推断              |

**合计估计：2500-3500 行** 高度专业的 C++ 和 Python 代码。而用 sherpa-onnx，核心调用只有三行：`accept_waveform` + `decode_stream` + `get_result`。

---

## 5. 本项目中 sherpa-onnx 的使用全景

```
项目代码层：
  main.py          ← 主循环：80ms 取帧 → 喂 KWS/ASR
  wakeword/detector.py  ← KeywordSpotter 封装（唤醒词检测）
  asr/engine.py         ← OnlineRecognizer 封装（实时+文件转写）
  web/server.py         ← FastAPI 路由，桥接 IPC → WebSocket

sherpa-onnx 引擎层：
  KeywordSpotter       ← 读取 keywords.txt，在解码中偏置目标词
  OnlineRecognizer     ← 流式识别，含端点检测 + 热词
  OfflinePunctuation   ← CT-Transformer 标点恢复

ONNX Runtime 层：
  加载 encoder.onnx / decoder.onnx / joiner.onnx
  执行底层矩阵乘法、卷积、注意力等算子
  全部 CPU 推理（provider="cpu"）
```

---

## 关联文档

- [语音推理引擎选型详解](语音推理引擎选型详解.md) — 为什么选 sherpa-onnx 而不是裸 ONNX Runtime
- [为什么新增唤醒词不需要重训](为什么新增唤醒词不需要重训.md) — 热词偏置的"推理时生效"为什么让加词免于重训
- [sherpa-onnx API 使用清单](../../技术设计/sherpa_onnx-API使用清单.md) — 全部 API（应用程序接口） 调用点与参数
- [推理引擎与模型的关系](推理引擎与模型的关系.md) — Transducer 架构与三个 ONNX 模型的分工

---

*文档状态：v1.3 · 2026-08-14 · 概念补充：步骤 1 的"② 分帧"扩写——补"为什么必须切帧（短时平稳）"、"为什么是 25ms"、"为什么帧移 10ms 要重叠"三问三答，讲透分帧原理。*

*历史版本：v1.2 · 2026-08-14 · 新增步骤 1.5「特征提取器源码：一套入口、四类实现」（源码级说明：FeatureExtractor 按 is_mfcc/is_whisper/is_t_one 分发到 OnlineMfcc/OnlineWhisperFbank/OnlineRawAudioSamples/OnlineFbank 四个实现；不同模型靠 FeatureExtractorConfig 参数区分；Whisper 是独立实现特例）。*

*历史版本：v1.1 · 2026-08-14 · 澄清补充：步骤 1 末尾新增警示框——"别把这 80 维特征导出喂给别的模型"（sherpa 的 FBank 带预加重+流式 CMVN，与 Whisper 等前端参数不同，特征必须按目标模型训练配置重新提取）。*

*历史版本：v1 · 2026-08-12*

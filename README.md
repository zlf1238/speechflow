# speechflow

实时麦克风监听 + 唤醒词检测 + 语音转文字服务，带有 Web 管理后台。

7×24 小时运行于 Windows 台式机（纯 CPU），使用 **sherpa-onnx** 统一技术栈：
- 自定义中文唤醒词（文本配置，无需录音训练）
- 唤醒后实时语音转文字
- 录音文件 Web 上传转文字

---

## 架构

```
                    ┌─────────────────────────────────────────┐
                    │              speechflow                  │
                    │                                          │
 麦克风(80ms帧) ──→│  sherpa-onnx KeywordSpotter(KWS模型)     │
                    │      ↓ 命中唤醒词                        │
                    │  VAD判停(Silero VAD, sherpa-onnx VadModel)│
                    │      ↓ 人声结束                           │
                    │  整段缓冲 → AudioProcessor(标准化+GTCRN  │
                    │   降噪+Paraformer识别+标点恢复)          │
                    │      ↓                                   │
                    │  整句文字 → IPC广播 → Web后台展示         │
                    │                                          │
  Web上传文件 ──→│  AudioProcessor(共用，model参数选链)       │
                    │      ↓                                   │
                    │  返回 JSON → Web页面显示                 │
                    │                                          │
 Web管理后台 (127.0.0.1:19531)                                 │
  ├── / → 实时状态 + ASR 结果列表                              │
  ├── /transcribe → 文件上传转文字                             │
  └── WebSocket → 唤醒词文本管理                                │
                    └─────────────────────────────────────────┘
```

### 两状态切换（idle / listening）

```
  ┌──────────┐  命中唤醒词  ┌────────────┐
  │  IDLE    │ ──────────→ │ LISTENING  │
  │ (只跑KWS)│              │ (VAD判停+   │
  └──────────┘              │  整段缓冲)   │
       ↑                    └────────────┘
       │                          │
       │                          │ VAD静音≥2s（且最短展示≥0.8s）
       │                          ↓
       │                    AudioProcessor 整句识别 → 广播 final_text
       └──────────────────────────────────┘
            冷却期(3s，回落时重置)后回 IDLE
            （聆听绝对超时兜底 15s，超时强制回落）
```

## 功能

| 功能 | 说明 |
|:----|:------|
| **自定义中文唤醒词** | 使用 sherpa-onnx KWS（中英双语 Zipformer，开放词表），文本配置唤醒词，无需录音训练 |
| **实时语音转文字** | 唤醒后 VAD 判停 + Paraformer 非流式整句识别（AudioProcessor 统一降噪），说话结束自动出整句结果 |
| **录音文件转文字** | Web 界面上传 WAV/MP3 文件，返回文字结果 |
| **Silero VAD 判停** | sherpa-onnx VadModel 帧级语音活动检测替代能量检测，嘈杂环境下判停更准 |
| **输出自动加标点** | 基于 sherpa-onnx [CT-Transformer](docs/对外讲解/Transformer是什么.md) 标点恢复模型，为无标点的识别结果补回中文/英文标点（缺失时自动降级） |
| **Web 管理后台** | 暗色主题管理界面，实时状态、唤醒词管理、文件上传转文字 |
| **IPC 广播** | 通过本地 TCP socket 广播事件（供外部 UI 进程使用） |

## Windows IDEA + WSL 双环境注意事项

这个项目会同时被 Windows IDEA 和 WSL 里的工具修改同一份 `D:\...` 代码，建议遵守以下约定：

1. **行尾统一 LF**
   - 项目已有 `.editorconfig`，并新增 `.gitattributes`。
   - 源码、配置、文档统一使用 LF；`.bat/.cmd/.ps1` 保留 CRLF。
   - Windows 的 PyCharm/IDEA 打开旧文件后保存时，会自动按 `.editorconfig` 转成 LF。
   - 代码里的文本文件写入也已强制 `newline="\n"`，避免 Windows Python 把 `keywords.txt`、`wakewords_state.json`、`config.yaml` 等写回 CRLF。

2. **Python 环境分开**
   - Windows 使用现有 `.venv`（Windows Python）。
   - WSL 不要使用 `.venv/`，里面是 Windows 的 `.exe/.pyd`。
   - WSL 请执行：
     ```bash
     bash tools/setup_wsl.sh
     # 之后使用（默认装在 ~/.venvs/speechflow）
     source ~/.venvs/speechflow/bin/activate
     python main.py
     ```

3. **前端 node_modules 分开**
   - `web/frontend/node_modules` 里的 `esbuild` 等原生依赖是平台相关的。
   - Windows 装一次，WSL 里再执行一次 `cd web/frontend && npm ci`。
   - 不要 Windows 和 WSL 共用同一个 `node_modules`，否则 `vite` 可能报 `esbuild: Invalid platform`。

4. **不要同时运行/构建**
   - 避免 Windows IDEA 和 WSL 同时跑 `python main.py`、`npm run build`、pytest。
   - 同一份 D 盘文件同时写会有文件锁和缓存冲突风险。
   - 建议：Windows 负责编辑，WSL 负责跑命令；或同一时刻只保留一个运行实例。

5. **路径不要写死**
   - 代码中已尽量改为基于项目根目录的绝对路径。
   - 你写新代码时也请用 `Path(__file__).resolve().parent` 或配置项，不要写 `D:\...` 或 `/mnt/d/...`。

6. **Git（如果之后启用）**
   - 建议在 Windows 和 WSL 都执行：
     ```bash
     git config core.autocrlf false
     git config core.filemode false
     ```
   - `.gitignore` 已忽略 `.venv/`、`.venv-linux/`、`node_modules/`、日志、上传文件等。

7. **WSL 访问 /mnt/d 的文件权限**
   - NTFS 挂载默认不保留 Linux 权限，`chmod +x` 可能不生效。
   - 如果 WSL 里执行脚本遇到权限问题，可在 `/etc/wsl.conf` 配置：
     ```ini
     [automount]
     enabled = true
     options = "metadata,umask=022,fmask=113"
     ```
     然后重启 WSL。日常直接用 `bash xxx.sh` 则不受影响。

## 快速开始

### Windows 运行指南

#### 1. 安装 Python

确保已安装 Python 3.10+（推荐 3.13），安装时勾选 **"Add Python to PATH"**。

打开 PowerShell 或 CMD，验证安装：

```powershell
python --version
pip --version
```

#### 2. 安装依赖

在项目目录下执行：

```powershell
pip install -r requirements.txt
```

如果 `sherpa-onnx` 安装速度慢，可以指定国内镜像：

```powershell
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

> **注意**：sherpa-onnx 包含 C++ 扩展库（约 10-30MB），首次安装可能稍慢。
> 如果安装失败，可尝试先装 `pip install sherpa-onnx --only-binary=:all:`。

#### 3. 准备模型文件

**方式一：一键下载脚本（推荐）**

```powershell
python download_models.py
```

脚本自动完成：下载 KWS 唤醒词模型（~31MB）+ Paraformer 非流式 ASR 模型（`model.int8.onnx` 约 238MB）+ GTCRN 降噪模型（约 0.5MB）+ Silero VAD 模型（约 0.6MB）→ 解压/放置到 `models\` 约定目录 → 创建默认唤醒词文件 `models\keywords.txt`（"你好助手"）→ 校验文件完整性。已存在的文件自动跳过，网络中断后重跑即可续传补齐。

> **安装后验证**：模型就绪后运行 `pytest tests/test_kws.py tests/test_transcribe.py tests/test_cer_eval.py -q` 应全部通过（`test_cer_eval` 为降噪保真度评测，见技术设计 §3.6.6）；剩余 1 个 skip（`test_enhanced_preprocess`）为 scipy 未安装，`pip install scipy` 后启用增强级。

> 脚本从 GitHub Releases 下载，国内网络慢或超时可重试几次；仍失败则用下面的手动方式。

**方式二：从 WSL 复制（如果模型已在 WSL 中下载）**

```powershell
copy \\wsl.localhost\Ubuntu\mnt\d\PycharmProjects\speechflow\models\* .\models\ /E
```

**方式三：手动下载解压**

```powershell
# 下载 KWS 模型（~5MB）
# 浏览器打开：https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/
# 下载 sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20.tar.bz2
# 用 7-Zip 解压到 models\kws-zipformer-zh-en\

# 下载 ASR 模型（Paraformer 非流式 int8，约 238MB）
# 浏览器打开：https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/
# 下载 sherpa-onnx-paraformer-zh-int8-2025-10-07.tar.bz2
# 用 7-Zip 解压到 models\paraformer-zh\

# 下载 GTCRN 降噪模型（约 0.5MB，可选但推荐）
# 浏览器打开：https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/
# 下载 gtcrn_simple.onnx，放到 models\denoiser-gtcrn\model.onnx

# 下载 Silero VAD 模型（约 0.6MB，可选但推荐）
# 浏览器打开：https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/
# 下载 silero_vad.onnx，放到 models\vad\silero_vad.onnx
```

**标点恢复模型（~280MB，可选但推荐）——脚本不包含，需手动：**

```powershell
# 浏览器打开：https://github.com/k2-fsa/sherpa-onnx/releases/download/punctuation-models/
# 下载 sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12.tar.bz2
# 用 7-Zip 解压后，把里面的 model.onnx 放到 models\punct-zh\model.onnx
# 注：该目录只需 model.onnx 一个文件，其余 README/config/脚本可删除。
```

最终模型目录结构应如下：

```
models\
├── kws-zipformer-zh-en\     # KWS 唤醒词模型
│   ├── encoder-...int8.onnx
│   ├── decoder-....onnx
│   ├── joiner-...int8.onnx
│   └── tokens.txt
├── paraformer-zh\           # ASR 语音识别模型（Paraformer 非流式 int8）
│   ├── model.int8.onnx
│   └── tokens.txt
├── denoiser-gtcrn\          # GTCRN 降噪模型（可选但推荐）
│   └── model.onnx
├── vad\                     # Silero VAD 模型（可选但推荐）
│   └── silero_vad.onnx
├── punct-zh\                # 标点恢复模型（可选）
│   └── model.onnx
└── keywords.txt             # 唤醒词列表
```

> **标点模型是可选的**：缺失时程序仍正常运行，只是识别结果不含标点（仅打印一条告警）。`download_models.py` 脚本不包含此模型，需要时按上面的链接手动放置。

#### 4. 配置唤醒词

编辑 `models\keywords.txt`，每行一个唤醒词（中文自动转拼音）：

```
n ǐ h ǎo zh ù sh ǒu @你好助手
```

也可以启动后在 Web 管理后台直接输入中文添加。

#### 5. 确认麦克风设备

```powershell
python diagnose_mic.py
```

列出所有可用的音频输入设备，确认你的麦克风在列表中。

#### 6. 启动服务

```powershell
python main.py
```

正常启动后你会看到：

```
Web 管理后台: http://127.0.0.1:19531
监听已启动，等待唤醒词...
```

#### 7. 打开管理后台

浏览器访问 **http://127.0.0.1:19531**

在 Web 界面可以：
- 查看实时运行状态
- 添加/删除唤醒词（输入中文文本，无需录音）
- 查看唤醒历史
- 编辑配置（阈值、冷却期等）

#### 8. (可选) 注册为 Windows 服务

使用 NSSM 注册为系统服务，开机自启：

```powershell
nssm install speechflow
```

在弹出的 GUI 中填写：
- **Path**: `C:\Python313\python.exe`
- **Arguments**: `D:\path\to\speechflow\main.py`
- **Startup dir**: `D:\path\to\speechflow`
- **Output (stdout)**: `D:\path\to\speechflow\logs\stdout.log`
- **Error (stderr)**: `D:\path\to\speechflow\logs\stderr.log`

## 配置

编辑 `config.yaml`：

```yaml
sherpa:
  kws:
    model_dir: models/kws-zipformer-zh-en        # KWS 模型目录
    keywords_file: models/keywords.txt            # 唤醒词列表
  asr:
    model_dir: models/paraformer-zh              # Paraformer 非流式 ASR 模型目录
    denoiser_model: models/denoiser-gtcrn/model.onnx  # GTCRN 降噪模型（可选）
    vad_model: models/vad/silero_vad.onnx        # Silero VAD 模型（可选）
    # 标点恢复模型 onnx 路径（可选）。缺省使用 models/punct-zh/model.onnx；
    # 文件不存在时自动降级为无标点输出，不影响识别。设为 null 即走默认路径。
    punctuation_model: null
  audio_router:
    default_model: auto                          # 链路选择：auto/standard/enhanced
    snr_threshold: 15                            # SNR 阈值（dB），低于此值自动走增强链路
    snr_analysis_enabled: true                   # 是否启用 SNR 自动分析

buffer:
  pre_trigger_seconds: 3                          # 唤醒前缓冲时长（秒）

ipc:
  enabled: true                                   # 是否启用 IPC 广播
  port: 19530                                     # IPC 端口（Web 管理端口自动 +1）
```

## 标点恢复（可选功能）

ASR 模型本身是 Transducer，输出不含任何标点。speechflow 额外加载一个 sherpa-onnx 的
**CT-Transformer 标点恢复模型**（`models/punct-zh/model.onnx`），在识别结果上补回中文/英文标点。
模型本身支持中英混排（如 `this is a test我们今天开会` → `this is a test，我们今天开会。`）。

### 行为说明

| 输出场景 | 是否加标点 | 说明 |
|:--------|:----------|:-----|
| 文件转写 `/api/transcribe` | ✅ 是 | 整段结果在返回前统一加标点 |
| 唤醒后一句话的 `final_text` | ✅ 是 | VAD 判停后整句识别（AudioProcessor）的最终文本加标点 |
| 实时逐字 `realtime_text` | ❌ 否 | 刻意保持裸文本，避免标点随打字过程反复跳变影响体验 |

### 降级策略（安全）

- 标点模型文件不存在、加载失败、推理异常或输入为空时，`add_punctuation()` **原样返回原文**，
  并仅打印一条告警，**不会阻断任何识别链路**。
- 即：没有标点模型也能照常使用语音转文字，只是结果不带标点。

### 自定义路径

通过 `config.yaml` 的 `sherpa.asr.punctuation_model` 指定任意位置（绝对或相对路径）。
设为 `null`（默认）时回落到 `models/punct-zh/model.onnx`。

## 项目结构

```
├── main.py                    # 主入口（三状态机）
├── config.yaml                # 配置文件
├── requirements.txt           # 依赖清单
│
├── audio/
│   ├── capture.py             # 麦克风捕获（sounddevice）
│   └── ring_buffer.py         # 环形缓冲区
│
├── wakeword/
│   ├── detector.py            # 唤醒词检测器（sherpa-onnx KeywordSpotter）
│   └── __init__.py
│
├── asr/                       # 语音识别模块
│   ├── processor.py           # AudioProcessor 统一处理器（标准化+GTCRN降噪+Paraformer+标点）
│   ├── router.py              # AudioRouter 链路路由（source+model → enhanced 决策 + SNR 分析）
│   ├── uploads.py             # 上传文件落盘 + 30 天清理
│   ├── preprocess.py          # 增强级预处理（BPF+MEDFILT，仅文件转写增强链路）
│   ├── exceptions.py          # 异常定义（DecodeError 等）
│   └── __init__.py
│
├── vad/                       # VAD 帧级语音活动检测（SileroVAD，判停驱动）
│   └── __init__.py            # VADDetector / create_vad
│
├── utils/
│   ├── config.py              # 配置加载 + 保存
│   ├── logger.py              # 日志管理（轮转）
│   └── ipc.py                 # IPC 服务器
│
├── web/
│   ├── server.py              # FastAPI Web 服务（API + WebSocket）
│   └── templates/
│       └── index.html         # 管理后台界面（暗色主题）
│
└── models/                    # 模型文件目录
    ├── kws-zipformer-zh-en/   # KWS 模型（~3M 参数，~5MB）
    ├── paraformer-zh/         # ASR 模型（Paraformer 非流式 int8，~50MB）
    ├── denoiser-gtcrn/        # GTCRN 降噪模型（可选，~1-5MB）
    ├── vad/                   # Silero VAD 模型（可选，~2MB）
    ├── punct-zh/              # 标点恢复模型（可选，~280MB，仅 model.onnx）
    └── keywords.txt           # 唤醒词列表
```

## 技术栈

| 组件 | 技术 |
|:----|:------|
| 音频捕获 | sounddevice |
| 唤醒词检测 | sherpa-onnx KeywordSpotter（Zipformer Transducer） |
| 语音识别 | sherpa-onnx OfflineRecognizer（Paraformer 非流式 int8） |
| 降噪 | sherpa-onnx OfflineSpeechDenoiser（GTCRN） |
| 说话结束判定 | sherpa-onnx VadModel（SileroVAD，帧级语音活动检测） |
| 标点恢复 | sherpa-onnx OfflinePunctuation（CT-Transformer 中英标点模型，可选） |
| Web 框架 | FastAPI + uvicorn |
| 前端 | Vue 3（单页暗色主题，`web/frontend/`） |
| 实时通信 | WebSocket（唤醒词管理 + 转写结果桥接） |
| 进程守护 | NSSM（Windows 服务） |

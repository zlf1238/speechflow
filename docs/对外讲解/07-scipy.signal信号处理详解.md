---
tags:
  - 对外讲解
  - scipy.signal
  - 信号处理
aliases:
  - scipy.signal详解
  - 信号处理专题
created: 2026-08-20
---

# scipy.signal 信号处理详解

> 一句话：scipy.signal 是 Python 科学计算生态中最完整的数字信号处理（DSP，Digital Signal Processing）工具箱——滤波器设计、频谱分析、波形生成、时频变换一站式覆盖。本文逐一拆解它的技术名词、核心能力和真实使用场景，并说明它在本项目（SpeechFlow）音频链路中的定位。
>
> 关联：[06-音频链路详解](06-音频链路详解.md)（§3.4 为什么不用 scipy.signal）· [01-技术选型总纲](01-技术选型总纲.md)（决策点 7）

---

## 0. 什么是 scipy.signal

`scipy.signal` 是 SciPy 库（Scientific Python，科学计算库）中的信号处理子模块，提供：

- **滤波器设计与应用**（Filter Design & Application）
- **频谱分析**（Spectral Analysis）
- **波形生成**（Waveform Generation）
- **时频变换**（Time-Frequency Transforms）
- **重采样**（Resampling）
- **峰值检测**（Peak Finding）

它建立在 numpy 数组之上，所有输入输出都是 numpy ndarray，与整个科学计算生态无缝衔接。

```python
import numpy as np
from scipy import signal
```

---

## 1. 技术名词解释

### 1.1 滤波器（Filter）

**定义**：对信号进行"选择性通过"或"选择性抑制"的数学运算。类比：咖啡滤纸只让液体通过、留下咖啡渣。

| 术语 | 英文 | 解释 |
|:---|:---|:---|
| **低通滤波器** | Low-pass Filter | 让低频信号通过、抑制高频。用途：去除高频噪声 |
| **高通滤波器** | High-pass Filter | 让高频信号通过、抑制低频。用途：去除直流偏移、低频漂移 |
| **带通滤波器** | Band-pass Filter | 只让某一频率范围通过。用途：语音处理中提取 300Hz-3400Hz 的人声频段 |
| **带阻滤波器** | Band-stop / Notch Filter | 抑制某一频率范围。用途：去除 50Hz 工频干扰 |
| **截止频率** | Cutoff Frequency | 滤波器开始"衰减"的频率点，通常定义为 -3dB（信号功率衰减到一半） |
| **阶数** | Order | 滤波器的"陡峭程度"。阶数越高，过渡带越窄（更陡），但计算量越大、可能引入相位失真 |

### 1.2 FIR 与 IIR

这是两种基本的滤波器架构：

| 类型 | 全称 | 原理 | 优点 | 缺点 |
|:---|:---|:---|:---|:---|
| **FIR** | Finite Impulse Response（有限脉冲响应） | 用有限个系数做加权求和，无反馈 | **线性相位**（不扭曲波形形状）、永远稳定 | 要达到同样陡峭需要更多系数（计算量大） |
| **IIR** | Infinite Impulse Response（无限脉冲响应） | 有反馈回路，输出会影响后续计算 | 少量系数就能做陡峭滤波（计算量小） | 相位非线性（可能扭曲波形）、设计不当会不稳定 |

**类比**：FIR 像"手动按摩"——每一下都是独立的，力度可控；IIR 像"按摩椅"——有记忆和反馈，效率高但可能"越按越猛"（不稳定）。

### 1.3 频谱分析（Spectral Analysis）

| 术语 | 英文 | 解释 |
|:---|:---|:---|
| **FFT** | Fast Fourier Transform（快速傅里叶变换） | 把时域信号（波形随时间变化）转换为频域信号（各频率成分的强度）。类比：把一首歌拆成"低音鼓在多大音量、人声在多大音量、吉他在多大音量" |
| **功率谱密度** | PSD, Power Spectral Density | 各频率成分的"功率"分布，单位通常是 V²/Hz。用途：判断信号能量集中在哪些频率 |
| **频谱图/语谱图** | Spectrogram | 三维图：时间 × 频率 × 强度。语音处理中的"声纹"就是语谱图 |
| **窗函数** | Window Function | 做 FFT 时对信号加"窗"，减少频谱泄漏（spectral leakage）。常用：汉宁窗（Hanning）、汉明窗（Hamming）、布莱克曼窗（Blackman） |

### 1.4 时频变换（Time-Frequency Transforms）

| 术语 | 英文 | 解释 |
|:---|:---|:---|
| **STFT** | Short-Time Fourier Transform（短时傅里叶变换） | 把信号切成短段，每段做 FFT，得到"随时间变化的频谱"——即语谱图。是语音处理的核心工具 |
| **CWT** | Continuous Wavelet Transform（连续小波变换） | 用"小波"（短小的波形模板）在不同尺度和位置上与信号做相关。优点：低频用长窗（频率分辨率高）、高频用短窗（时间分辨率高），比 FFT 更灵活 |
| **小波** | Wavelet | 一小段有始有终的波形，既能捕捉频率又能捕捉时间位置。类比：FFT 是"用尺子量"，CWT 是"用放大镜看" |

### 1.5 其他核心概念

| 术语 | 英文 | 解释 |
|:---|:---|:---|
| **采样率** | Sample Rate | 每秒采多少个点，单位 Hz。人耳能听 20kHz，CD 音质 44.1kHz（奈奎斯特定理：至少是最高频率的 2 倍） |
| **奈奎斯特频率** | Nyquist Frequency | 采样率的一半，是能无失真表示的最高频率。16kHz 采样率 → 8kHz 奈奎斯特频率 |
| **混叠** | Aliasing | 采样率不够高时，高频信号"伪装"成低频（像电影里车轮反转）。解决：采样前加抗混叠滤波器 |
| **希尔伯特变换** | Hilbert Transform | 构造"解析信号"（analytic signal），分离瞬时幅度和瞬时频率。用途：包络检测、调制解调分析 |
| **重采样** | Resampling | 改变信号的采样率。上采样（upsample）增加点数、下采样（downsample）减少点数 |
| **卷积** | Convolution | 两个信号的"滑动乘积和"。滤波的本质就是信号与滤波器系数做卷积 |
| **互相关** | Cross-correlation | 衡量两个信号在不同时间偏移下的相似度。用途：回声检测、模板匹配 |
| **包络检测** | Envelope Detection | 提取信号振幅的"轮廓"。用途：提取语音的响度变化曲线 |

---

## 2. 核心能力与代码示例

### 2.1 滤波器设计与应用

scipy.signal 提供从"指定规格"到"得到系数"的完整工具链：

```python
from scipy import signal
import numpy as np

# ── 场景 1：设计一个低通滤波器，截止频率 3000Hz，采样率 16000Hz ──
# butter() 设计 IIR 滤波器（Butterworth 类型，最平坦响应）
b, a = signal.butter(
    N=6,              # 6 阶（36dB/十倍频衰减斜率）
    Wn=3000,          # 截止频率 3000Hz
    btype='low',      # 低通
    fs=16000          # 采样率
)
# b, a 是分子/分母系数——FIR 只有 b，IIR 有 b 和 a

# 应用滤波器
filtered = signal.filtfilt(b, a, data)  # filtfilt：零相位滤波（前向+反向，消除相位延迟）

# ── 场景 2：设计一个带通滤波器 300-3400Hz（电话语音频段）──
b, a = signal.butter(
    N=4,
    Wn=[300, 3400],   # 通带范围
    btype='band',
    fs=16000
)
filtered = signal.lfilter(b, a, data)  # lfilter：单向滤波（有相位延迟，但因果——适合实时处理）

# ── 场景 3：设计 FIR 滤波器（线性相位）──
numtaps = 101  # 滤波器长度（阶数 + 1）
fir_coeff = signal.firwin(
    numtaps=numtaps,
    cutoff=3000,
    fs=16000
)
filtered = signal.filtfilt(fir_coeff, [1.0], data)  # FIR 只有 b，a=[1.0]
```

**filtfilt vs lfilter**：
- `filtfilt`（零相位）：前向滤波再反向滤波，相位延迟为零，但**不能用于实时处理**（需要看到未来数据）
- `lfilter`（因果）：单向滤波，有相位延迟，但**适合实时流式处理**

### 2.2 频谱分析

```python
from scipy import signal
import numpy as np

# ── 场景 1：计算功率谱密度（PSD）──
# welch() 用 Welch 方法估计 PSD（分段加窗取平均，减少方差）
freqs, psd = signal.welch(
    data,             # 输入信号
    fs=16000,         # 采样率
    nperseg=1024,     # 每段长度
    noverlap=512,     # 段间重叠
    window='hann'     # 汉宁窗
)
# freqs: 频率轴，psd: 对应频率的功率谱密度
# 用途：判断语音能量集中在哪些频段

# ── 场景 2：计算语谱图（Spectrogram）──
f, t, Sxx = signal.spectrogram(
    data,
    fs=16000,
    nperseg=256,      # 256 点 = 16ms（16000×0.016）
    noverlap=128,     # 50% 重叠
    window='hann'
)
# f: 频率轴，t: 时间轴，Sxx: 强度矩阵（频率×时间）
# 用途：可视化语音信号的时频特性

# ── 场景 3：FFT 直接计算 ──
fft_result = np.fft.fft(data)
magnitude = np.abs(fft_result)        # 幅度谱
phase = np.angle(fft_result)          # 相位谱
freqs = np.fft.fftfreq(len(data), d=1/16000)  # 频率轴
```

### 2.3 重采样

```python
from scipy import signal

# ── 场景 1：精确重采样（非整数比）──
# resample 用 FFT 实现，适合"离线"处理
resampled = signal.resample(data, num=len(data) * 44100 // 16000)
# 把 16kHz 信号重采样到 44.1kHz

# ── 场景 2：高效重采样（整数比）──
# decimate 适合下采样（如 48kHz → 16kHz，3 倍下采样）
downsampled = signal.decimate(data, q=3, ftype='fir')
# 抗混叠滤波后再下采样，避免混叠

# ── 场景 3：上采样（插值）──
upsampled = signal.resample_poly(data, up=3, down=1)
# 用多相滤波器实现，比零填充更平滑
```

### 2.4 波形生成

```python
from scipy import signal
import numpy as np

# ── 场景 1：生成正弦波（测试信号）──
t = np.linspace(0, 1, 16000)  # 1 秒，16kHz 采样
sine = signal.sweep_poly(
    t,                      # 时间轴
    np.poly1d([1000, 2000]) # 频率从 1000Hz 线性扫描到 2000Hz
)

# ── 场景 2：生成啁啾信号（Chirp）──
# chirp 是扫频信号的经典实现
chirp = signal.chirp(
    t=t,
    f0=100,    # 起始频率
    f1=8000,   # 终止频率
    method='log',  # 对数扫频（更符合人耳感知）
    phi=0
)

# ── 场景 3：生成高斯白噪声（模拟噪声环境）──
noise = signal.white_noise(N=16000, dtype=np.float32)
# 或更精确地控制功率
noise = np.random.normal(0, 0.01, size=16000)  # 均值 0，标准差 0.01
```

### 2.5 峰值检测与形态学

```python
from scipy import signal
import numpy as np

# ── 场景 1：检测信号峰值 ──
peaks, properties = signal.find_peaks(
    data,
    height=0.1,        # 最小高度
    distance=100,      # 峰间最小距离
    prominence=0.05    # 最小突出度（比周围高多少）
)
# 用途：检测心电图 R 波、语音能量峰值、节拍检测

# ── 场景 2：信号形态学处理 ──
# 检测信号的包络（振幅轮廓）
envelope, _ = signal.hilbert(data)  # 希尔伯特变换求包络
envelope = np.abs(signal.hilbert(data))  # 取绝对值得到瞬时幅度

# ── 场景 3：互相关——模板匹配 ──
correlation = signal.correlate(data, template, mode='valid')
# 在 data 中找到与 template 最相似的位置
# 用途：回声定位、语音关键词检测（DTW 的前身）
```

---

## 3. 使用场景详解

### 3.1 语音信号预处理（典型管道）

在语音识别之前，scipy.signal 能做的预处理比 numpy 更精细：

```python
from scipy import signal
import numpy as np

def preprocess_audio(raw_pcm: np.ndarray, sr: int = 16000) -> np.ndarray:
    """语音预处理管道（scipy.signal 版）"""

    # Step 1: 预加重（pre-emphasis）——提升高频、平衡频谱
    # 高通 FIR 滤波器：y[n] = x[n] - 0.97 * x[n-1]
    b_pre = [1.0, -0.97]
    a_pre = [1.0]
    pre_emphasized = signal.lfilter(b_pre, a_pre, raw_pcm.astype(np.float32))

    # Step 2: 去除 50Hz 工频干扰（陷波滤波器）
    b_notch, a_notch = signal.iirnotch(
        w0=50,           # 陷波频率
        Q=30,            # 品质因数（Q 越大陷波越窄）
        fs=sr
    )
    denoised = signal.filtfilt(b_notch, a_notch, pre_emphasized)

    # Step 3: 带通滤波——只保留语音频段 80-8000Hz
    b_bp, a_bp = signal.butter(
        N=4,
        Wn=[80, 8000],
        btype='band',
        fs=sr
    )
    bandpassed = signal.filtfilt(b_bp, a_bp, denoised)

    # Step 4: 归一化到 [-1, 1]
    peak = np.max(np.abs(bandpassed))
    if peak > 0:
        bandpassed = bandpassed / peak * 0.95

    return bandpassed
```

**对比 numpy 版（SpeechFlow 现用）**：
- numpy 版只做 peak 归一和静音裁剪（2 步）
- scipy.signal 版增加了预加重、陷波滤波、带通滤波（4 步），质量更高但计算量更大

### 3.2 实时音频降噪

```python
from scipy import signal
import numpy as np

class RealtimeNoiseReducer:
    """基于谱减法的实时降噪"""

    def __init__(self, sr=16000, frame_size=512):
        self.sr = sr
        self.frame_size = frame_size
        self.noise_profile = None  # 静音段的噪声频谱

    def estimate_noise(self, noise_frames: np.ndarray):
        """用静音段估计噪声频谱"""
        # Welch 方法估计噪声的功率谱密度
        _, psd = signal.welch(noise_frames, fs=self.sr, nperseg=self.frame_size)
        self.noise_profile = psd

    def denoise_frame(self, frame: np.ndarray) -> np.ndarray:
        """对单帧做谱减法降噪"""
        # FFT 得到频谱
        spectrum = np.fft.rfft(frame)

        # 估计当前帧的功率谱
        current_psd = np.abs(spectrum) ** 2

        # 谱减：当前功率 - 噪声功率（置零处理）
        if self.noise_profile is not None:
            clean_psd = np.maximum(current_psd - self.noise_profile, 0)
            # 用原始相位 + 降噪后的幅度重建信号
            magnitude = np.sqrt(clean_psd)
            phase = np.angle(spectrum)
            clean_spectrum = magnitude * np.exp(1j * phase)
            clean_frame = np.fft.irfft(clean_spectrum)
            return clean_frame.astype(np.float32)
        return frame
```

### 3.3 音频特征提取（超越 FBank）

scipy.signal 能提取比 FBank 更丰富的特征：

```python
from scipy import signal
import numpy as np

def extract_features(audio: np.ndarray, sr: int = 16000) -> dict:
    """从音频中提取多种信号处理特征"""

    # ── 特征 1：MFCC（梅尔频率倒谱系数）的前置步骤 ──
    # 先做 STFT
    f, t, Zxx = signal.stft(
        audio, fs=sr,
        nperseg=512,       # 32ms 帧
        noverlap=384,      # 75% 重叠
        window='hann'
    )
    magnitude = np.abs(Zxx)  # 幅度谱
    power_spectrum = magnitude ** 2  # 功率谱

    # ── 特征 2：基频（F0）检测 ──
    # 用自相关方法检测基频
    autocorr = signal.correlate(audio, audio, mode='full')
    autocorr = autocorr[len(autocorr)//2:]  # 取正半部分
    # 找第一个峰值（排除零延迟）
    peaks, _ = signal.find_peaks(autocorr, distance=sr//500)
    if len(peaks) > 0:
        f0 = sr / peaks[0]  # 基频 = 采样率 / 自相关第一个峰值位置
    else:
        f0 = 0  # 非浊音（无声或清音）

    # ── 特征 3：过零率（Zero Crossing Rate）──
    # 信号过零次数 / 总样本数
    # 用途：区分浊音（低过零率）和清音（高过零率）
    zcr = np.sum(np.abs(np.diff(np.sign(audio)))) / (2 * len(audio))

    # ── 特征 4：短时能量 ──
    frame_len = int(0.025 * sr)  # 25ms
    frame_hop = int(0.010 * sr)  # 10ms
    n_frames = (len(audio) - frame_len) // frame_hop + 1
    energy = np.array([
        np.sum(audio[i*frame_hop : i*frame_hop+frame_len] ** 2)
        for i in range(n_frames)
    ])
    energy_db = 10 * np.log10(energy + 1e-10)  # 转 dB

    return {
        'magnitude': magnitude,
        'power_spectrum': power_spectrum,
        'f0': f0,
        'zcr': zcr,
        'energy_db': energy_db,
    }
```

### 3.4 工频干扰消除（实用场景）

在工厂、变电站等环境中，50Hz（中国）或 60Hz（美国）工频干扰是常见问题：

```python
from scipy import signal
import numpy as np

def remove_powerline_interference(audio: np.ndarray, sr: int = 16000,
                                   freq: float = 50.0) -> np.ndarray:
    """去除 50Hz 工频干扰及其谐波"""

    # 1. 去除 50Hz 基频
    b1, a1 = signal.iirnotch(w0=freq, Q=30, fs=sr)
    cleaned = signal.filtfilt(b1, a1, audio)

    # 2. 去除 100Hz 二次谐波（工频干扰常含谐波）
    b2, a2 = signal.iirnotch(w0=freq*2, Q=30, fs=sr)
    cleaned = signal.filtfilt(b2, a2, cleaned)

    # 3. 去除 150Hz 三次谐波
    b3, a3 = signal.iirnotch(w0=freq*3, Q=30, fs=sr)
    cleaned = signal.filtfilt(b3, a3, cleaned)

    return cleaned

# 对比：numpy 版只能做简单的能量门限，无法精确去除特定频率
```

### 3.5 音频质量评估

```python
from scipy import signal
import numpy as np

def audio_quality_metrics(clean: np.ndarray, degraded: np.ndarray,
                           sr: int = 16000) -> dict:
    """评估音频质量（信噪比、频谱失真等）"""

    # ── 1. 信噪比（SNR）──
    noise = clean - degraded
    snr = 10 * np.log10(np.sum(clean**2) / (np.sum(noise**2) + 1e-10))

    # ── 2. 频谱余弦相似度 ──
    # 两个信号频谱的相似度（范围 -1 到 1）
    f, t, Zxx_clean = signal.stft(clean, fs=sr, nperseg=512)
    _, _, Zxx_deg = signal.stft(degraded, fs=sr, nperseg=512)

    cos_sim = np.dot(
        np.abs(Zxx_clean).flatten(),
        np.abs(Zxx_deg).flatten()
    ) / (
        np.linalg.norm(np.abs(Zxx_clean)) *
        np.linalg.norm(np.abs(Zxx_deg)) + 1e-10
    )

    return {
        'snr_db': snr,
        'spectral_cosine_similarity': cos_sim,
    }
```

---

## 4. scipy.signal 在本项目中的定位

### 4.1 为什么 SpeechFlow 没用 scipy.signal

回顾 [06-音频链路详解](06-音频链路详解.md) §3.4 的论证：

| 原因 | 说明 |
|:---|:---|
| **功能不匹配** | 本项目只做 `np.sqrt`、`np.mean`、`np.percentile`、`np.interp`，全是 numpy 内置函数 |
| **增加体积** | scipy 本身 ~40MB（含 numpy），模型才 160MB，多 25% 体积无收益 |
| **依赖冗余** | scipy 依赖 numpy，引入它等于多一层间接依赖 |

**关键事实**：sherpa-onnx 内部已经用 ONNX Runtime 做了 FBank 特征提取（等价于 scipy.signal 的 STFT + Mel 滤波器组），不需要外部再做一次。

### 4.2 什么场景该用 scipy.signal

如果 SpeechFlow 要做以下任何一项，scipy.signal 就值得引入：

| 需求 | 用到的 scipy.signal 功能 | 复杂度 |
|:---|:---|:---|
| **去除工频干扰** | `iirnotch` 陷波滤波器 | 低 |
| **实时降噪** | `welch` + `fft` 谱减法 | 中 |
| **音频质量对比** | `spectrogram` + `correlate` | 中 |
| **自定义特征提取** | `stft` + `find_peaks` | 中 |
| **音频格式转换/重采样** | `resample` / `decimate` | 低 |
| **回声检测** | `correlate` 互相关 | 低 |
| **语音端点检测（VAD）** | `stft` + 能量阈值 | 低 |

### 4.3 替代 vs 共存

```
┌─────────────────────────────────────────────────────┐
│          什么时候该引入 scipy.signal？               │
│                                                     │
│  项目需求                     →  推荐方案           │
│  ─────────────────────────────────────────────      │
│  只做 int16→float32 + 归一   →  numpy 够了（现用）  │
│  要去除特定频率干扰          →  scipy.signal iirnotch│
│  要做频谱可视化              →  scipy.signal spectrogram│
│  要做实时降噪                →  scipy.signal + numpy │
│  要做音频质量评估            →  scipy.signal + numpy │
│  要做 MFCC/自定义特征        →  scipy.signal STFT   │
│                                                     │
│  结论：从"够用"到"需要精细处理"的拐点，             │
│       就是引入 scipy.signal 的时机。                │
└─────────────────────────────────────────────────────┘
```

---

## 5. 与其他库的对比

| 能力 | numpy（现用） | scipy.signal | librosa | pydub |
|:---|:---|:---|:---|:---|
| 格式转换 | ✅ `astype` | ❌ 不做 | ❌ 不做 | ✅（靠 ffmpeg） |
| 音量归一 | ✅ `np.max` | ✅ + `rescale` | ✅ `librosa.util.normalize` | ✅ `normalize` |
| 滤波器 | ❌ 手写循环 | ✅ `butter`/`firwin`/`filtfilt` | ❌ 不做 | ❌ |
| FFT/频谱 | ✅ `np.fft` | ✅ `welch`/`spectrogram` | ✅ `librosa.stft` | ❌ |
| 重采样 | ❌ 手写插值 | ✅ `resample`/`decimate` | ✅ `librosa.resample` | ✅（靠 ffmpeg） |
| 降噪 | ❌ | ✅ 谱减法基础 | ❌ | ❌ |
| 依赖体积 | ~30MB | ~40MB | ~50MB | ~100MB+ffmpeg |

---

## 6. 对外话术

> **30 秒版**：scipy.signal 是 Python 信号处理的"瑞士军刀"——滤波器设计、频谱分析、波形生成、重采样、峰值检测一站式覆盖。SpeechFlow 目前不需要这些能力（sherpa-onnx 内部已经做了 FBank 特征提取，上游只需要做格式转换和音量归一），所以选择更轻量的 numpy。但如果未来要做"去除工频干扰""实时降噪""音频质量评估"这类精细处理，scipy.signal 就是首选——它建立在 numpy 之上，所有输入输出都是 numpy 数组，与整个科学计算生态无缝衔接。

---

## 关联文档

- [06-音频链路详解](06-音频链路详解.md) — §3.4 为什么不用 scipy.signal（选型论证）
- [01-技术选型总纲](01-技术选型总纲.md) — 决策点 7：音频链路选型
- [02-语音识别基础](02-语音识别基础.md) — §1 FBank 特征提取（scipy.signal STFT 的替代方案）
- [03-引擎选型与实现](03-引擎选型与实现.md) — §2 sherpa-onnx 内部封装
- [05-语音识别专题](05-语音识别专题.md) — §2 转写模型选型

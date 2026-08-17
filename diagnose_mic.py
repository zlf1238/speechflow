"""麦克风捕获诊断：测试音频输入是否正常"""
import sys
import numpy as np
import sounddevice as sd
import time

sys.stdout.reconfigure(encoding='utf-8')

print("=" * 50)
print("麦克风诊断")
print("=" * 50)

# 列出所有输入设备
print("\n可用的音频输入设备:")
devices = sd.query_devices()
for i, dev in enumerate(devices):
    if dev['max_input_channels'] > 0:
        print(f"  [{i}] {dev['name']} (输入通道: {dev['max_input_channels']})")

# 自动选择第一个物理设备（跳过虚拟设备）
skip_keywords = ["声音映射器", "Sound Mapper", "主声音捕获"]
device = None
for i, dev in enumerate(devices):
    name = dev["name"]
    if dev['max_input_channels'] > 0:
        if any(k in name for k in skip_keywords):
            continue
        device = i
        break

# 如果没找到物理设备，回退到第一个可用设备
if device is None:
    for i, dev in enumerate(devices):
        if dev['max_input_channels'] > 0:
            device = i
            break

if device is None:
    print("❌ 未找到音频输入设备!")
    sys.exit(1)

print(f"\n使用设备: [{device}] {devices[device]['name']}")

# 捕获并计算音量
print("\n开始录音 5 秒，请对着麦克风说话...")
print("（说 'Alexa' 或随便说些什么）")
print("-" * 40)

rms_values = []
sample_rate = 16000
chunk_duration = 0.1  # 每 100ms 计算一次
chunk_samples = int(sample_rate * chunk_duration)

def audio_callback(indata, frames, time_info, status):
    if status:
        print(f"  状态: {status}")
    # 计算 RMS（均方根音量）
    rms = np.sqrt(np.mean(indata[:, 0].astype(np.float32) ** 2))
    rms_values.append(rms)
    # 显示音量条
    bar_length = int(min(rms / 500 * 50, 50))
    bar = "█" * bar_length + "░" * (50 - bar_length)
    print(f"\r  音量: |{bar}| {rms:.1f}", end="")

stream = sd.InputStream(
    device=device,
    samplerate=sample_rate,
    channels=1,
    dtype='int16',
    blocksize=chunk_samples,
    callback=audio_callback,
)

stream.start()
time.sleep(5)
stream.stop()
stream.close()

print("\n" + "-" * 40)

# 分析结果
if rms_values:
    max_rms = max(rms_values)
    avg_rms = sum(rms_values) / len(rms_values)
    print(f"\n📊 音量统计:")
    print(f"  最大 RMS: {max_rms:.1f}")
    print(f"  平均 RMS: {avg_rms:.1f}")
    if max_rms < 100:
        print("  ⚠️ 音量很低！麦克风可能没正常工作，或者离嘴太远")
    elif max_rms < 1000:
        print("  ✅ 音量正常")
    else:
        print("  ✅ 音量很好")
    
    # 用 OpenWakeWord 测试真实麦克风音频
    print(f"\n尝试用 OpenWakeWord 检测 'Alexa'...")
    from openwakeword import Model as OWWModel
    
    model = OWWModel(wakeword_models=["alexa"], inference_framework="onnx")
    print(f"模型已加载，内部名称: {list(model.models.keys())}")
    
    # 重新录音并实时检测
    print("\n重新录音 5 秒，请说 'Alexa' 2-3 次...")
    print("=" * 40)
    
    def detect_callback(indata, frames, time_info, status):
        chunk = indata[:, 0].copy()
        pred = model.predict(chunk)
        for name, score in pred.items():
            if score > 0:
                bar = "█" * int(score * 50)
                print(f"\r  {name}: {score:.4f} {bar}", end="")
            else:
                print(f"\r  {name}: {score:.4f}", end="")
    
    stream2 = sd.InputStream(
        device=device,
        samplerate=sample_rate,
        channels=1,
        dtype='int16',
        blocksize=int(sample_rate * 0.08),  # 80ms 帧
        callback=detect_callback,
    )
    stream2.start()
    time.sleep(5)
    stream2.stop()
    stream2.close()

print("\n\n诊断完成")

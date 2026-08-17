"""OpenWakeWord 模型诊断脚本：直接测试模型是否能正常输出"""
import sys
import os
import numpy as np

# 设置 UTF-8 编码
sys.stdout.reconfigure(encoding='utf-8')

print("=" * 50)
print("OpenWakeWord 模型诊断")
print("=" * 50)

# 1. 看看模型文件是否存在
model_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    ".venv/Lib/site-packages/openwakeword/resources/models/alexa_v0.1.onnx"
)
# 尝试其他可能的路径
import openwakeword
oww_dir = os.path.dirname(openwakeword.__file__)
model_path = os.path.join(oww_dir, "resources", "models", "alexa_v0.1.onnx")
print(f"\n模型路径: {model_path}")
print(f"文件存在: {os.path.exists(model_path)}")

# 2. 列出所有可用的模型文件
models_dir = os.path.join(oww_dir, "resources", "models")
print(f"\n模型目录: {models_dir}")
if os.path.exists(models_dir):
    for f in sorted(os.listdir(models_dir)):
        print(f"  {f} ({os.path.getsize(os.path.join(models_dir, f)) / 1024:.1f} KB)")
else:
    print("  目录不存在!")

# 3. 加载模型并测试预测
print("\n" + "=" * 50)
print("加载模型并测试推理...")
print("=" * 50)

from openwakeword import Model as OWWModel, MODELS

print(f"\n内置模型列表: {list(MODELS.keys())}")

try:
    # 用 ONNX 框架加载
    model = OWWModel(
        wakeword_models=["alexa"],
        inference_framework="onnx"
    )
    print(f"\n模型已加载!")
    print(f"模型内部 keys: {list(model.models.keys())}")
    
    # 生成一段测试音频（白噪声 + 模拟语音）
    print(f"\n生成测试音频...")
    
    # 先发一段长的连续音频（模拟说 "Alexa" 的 1 秒）
    test_duration = 1.0  # 1 秒
    test_samples = int(16000 * test_duration)
    # 模拟一个频率调制信号（类似人声）
    t = np.arange(test_samples) / 16000
    test_audio = (np.sin(2 * np.pi * 200 * t + 10 * np.sin(2 * np.pi * 3 * t)) * 5000).astype(np.int16)
    
    # 分多次送入（模拟实际使用场景，每次 20ms = 320 样本）
    print("逐帧送入 50 帧（每帧 20ms），观察预测值变化...")
    chunk_size = 320  # 20ms
    for i in range(50):
        chunk = test_audio[i * chunk_size:(i + 1) * chunk_size]
        if len(chunk) < chunk_size:
            chunk = np.pad(chunk, (0, chunk_size - len(chunk)), 'constant')
        pred = model.predict(chunk)
        score = pred.get("alexa_v0.1", 0)
        if i % 10 == 0 or score > 0.01:
            print(f"  帧 {i:3d}: alexa_v0.1 = {score:.6f}")
    
    # 再试一次大帧（80ms = 1280 样本）
    print("\n尝试 80ms 大帧...")
    big_chunk = test_audio[:1280]
    if len(big_chunk) < 1280:
        big_chunk = np.pad(big_chunk, (0, 1280 - len(big_chunk)), 'constant')
    
    # 用新的模型实例测试
    model2 = OWWModel(wakeword_models=["alexa"], inference_framework="onnx")
    pred2 = model2.predict(big_chunk)
    print(f"  80ms 帧: {pred2}")
    
    # 再送多帧，看分数是否变化
    for i in range(10):
        pred = model2.predict(big_chunk)
        print(f"  第 {i+1} 次 80ms 帧: alexa_v0.1 = {pred.get('alexa_v0.1', 0):.6f}")
    
except Exception as e:
    print(f"\n错误: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()

print("\n诊断完成")

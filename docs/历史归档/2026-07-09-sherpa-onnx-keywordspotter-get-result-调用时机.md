---
tags:
  - 历史记录
created: 2026-07-09
---

# sherpa-onnx KeywordSpotter get_result 调用时机

> 2026-07-09

---
status: current
---

# sherpa-onnx KeywordSpotter get_result 调用时机

## 问题

使用 `sherpa_onnx.KeywordSpotter` 做关键词检测时，KWS 模型加载成功、音频有声音，但永远返回"0 命中"。

## 根因

**`get_result` 必须在 `decode_stream` 循环内部每次 decode 后立即调用，命中即 `reset_stream`。** 循环全部跑完后才调一次 `get_result`，结果已被后续 decode 覆盖清空 → 永远返回空字符串。

`get_result` 返回的是**显示名字符串**（如 `"周望军"`、`"LIGHT_UP"`），不是 JSON。`json.loads()` 会抛 `JSONDecodeError`。

## 正确用法（参考官方 `keyword_spotter.py` Docstring）

```python
stream = spotter.create_stream()
stream.accept_waveform(sr, data)
stream.accept_waveform(sr, tail_paddings)
stream.input_finished()

while spotter.is_ready(stream):
    spotter.decode_stream(stream)
    r = spotter.get_result(stream)       # ← 循环内每次 decode 后立即取
    if r:
        print(f"命中: {r}")              # r 是显示名字符串，不是 JSON
        spotter.reset_stream(stream)      # ← 命中即重置
```

## 错误用法

```python
while spotter.is_ready(stream):
    spotter.decode_stream(stream)
r = spotter.get_result(stream)           # ❌ 循环外调一次 → 永远空串
result = json.loads(r)                    # ❌ 返回值不是 JSON → JSONDecodeError
```

## 涉及版本

sherpa-onnx >= 1.10.0（含 1.13.4）。这是 API 设计行为，不是 bug。

## 相关文件（本项目）

- `test_kws.py` — 循环外调 get_result + json.loads 误用
- `wakeword/detector.py` — 同上


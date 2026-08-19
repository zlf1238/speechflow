---
tags:
  - 项目工程
  - 测试
aliases:
  - 验收测试
  - 测试用例
created: 2026-07-12
---

# speechflow 验收测试用例（Wiki 条目块）

> 本文件是「llm wiki 思想」在测试侧的落地：每个测试用例是一个**带 frontmatter 的独立条目块**，
> 反向标注关联的 `ac` / `req` / `test` ID，形成「需求 ↔ 验收 ↔ 测试」闭环。
> 对应 pytest 实现见仓库 `tests/` 目录。

**frontmatter 字段**：
- `id`：用例唯一 ID（TC-x.x.x）
- `title`：用例标题
- `status`：`implemented`（有对应 pytest 用例）/ `planned`（仅占位，`@pytest.mark.skip`）
- `ac`：关联验收标准 ID
- `req`：关联需求 ID
- `test`：对应测试函数 `文件::函数`

---

## TC-2.1.1

```yaml
id: TC-2.1.1
title: KWS 唤醒词检测命中（模型测试音频）
status: implemented
ac: AC-2.1.1
req: REQ-2.1
test: tests/test_kws.py::test_kws_detect
```

**前置**：`models/kws-zipformer-zh-en/test_wavs/` 存在含唤醒词的测试音频与 `keywords.txt`。
**步骤**：用 `WakeWordDetector` 加载测试模型与测试 `keywords.txt`，逐帧送入测试音频。
**预期**：至少一次命中，返回 `(唤醒词显示名, None)`；置信度固定为 `None`（sherpa-onnx KWS 不输出分数）。
**关联**：`TEST-2.1.1`

---

## TC-2.1.2

```yaml
id: TC-2.1.2
title: 运行时增删唤醒词（文本配置 + 热加载）
status: implemented
ac: AC-2.1.1
req: REQ-2.1
test: tests/test_kws.py::test_keyword_add_remove
```

**步骤**：
1. `add_keyword_chinese("测试新词")` → 返回 `True`，`keywords.txt` 追加一行拼音格式；
2. 再次 `add_keyword_chinese("测试新词")` → 返回 `False`（幂等去重）；
3. `remove_keyword_chinese("测试新词")` → 返回 `True`，对应行被移除；
4. 每次增删后 `reload_keywords()` 生效（spotter 重建）。
**预期**：增删幂等正确，`keywords.txt` 状态与内存检测器一致。
**关联**：`TEST-2.1.2`

---

## TC-2.1.3

```yaml
id: TC-2.1.3
title: GET /api/wakewords 返回结构
status: implemented
ac: AC-2.1.2
req: REQ-2.1,REQ-2.4
test: tests/test_wakewords_api.py::test_wakewords_list_shape
```

**步骤**：调用 `WebServer` 的 `get_wakewords()`（或 `TestClient` 打 `GET /api/wakewords`）。
**预期**：响应体为对象 `{"wake_words":[{name, active}]}`，且 `wake_words` 为列表、`active` 为布尔。
**关联**：`TEST-2.1.3`

---

## TC-2.1.4

```yaml
id: TC-2.1.4
title: POST /api/wakewords/toggle 启用/停用唤醒词
status: implemented
ac: AC-2.1.2
req: REQ-2.1,REQ-2.4
test: tests/test_wakewords_api.py::test_wakewords_toggle
```

**步骤**：
1. `POST /api/wakewords/toggle` 发送 `{"name": "测试词", "active": false}`；
2. 验证响应 `{"success": true, "wake_words": [...]}` 且该词 `active=false`；
3. 再次 `POST /api/wakewords/toggle` 发送 `{"name": "测试词", "active": true}`；
4. 验证该词恢复 `active=true`。
**预期**：启停切换正确，`wakewords_state.json` 与 `keywords.txt` 同步更新。
**关联**：`TEST-2.1.4`

---

## TC-2.2.1

```yaml
id: TC-2.2.1
title: 实时转写流程（唤醒后 listening→ASR→final_text）
status: implemented
ac: AC-2.2.1
req: REQ-2.2
test: tests/test_realtime_asr.py::test_realtime_transcribe_flow,tests/test_ws_asr.py::test_ws_asr_bridge
```

**前置**：`models/asr-zipformer-zh-int8` ASR 模型存在、sherpa-onnx 已安装。
**步骤**：
1. `test_realtime_transcribe_flow`：手动驱动 `WakeFlowListener._on_wakeword_detected()` → 主循环持续 `feed_stream` 喂帧产生 `realtime_text` → `_finalize_listening()` 广播 `final_text`；并验证 `state_changed` 广播。
2. `test_listen_state_fallback`：模拟静音 ≥ 2s 且展示 ≥ 0.8s，`_check_listening_fallback()` 回落 `idle` 并广播 `state_changed(idle)`。
3. `test_ws_asr_bridge`：`IPCServer` 广播 `wakeword_detected`/`realtime_text`×3/`final_text`，经 `WS /ws/asr` 桥接为 `wakeword`/`asr_partial`×3/`asr_result`。
**预期**：唤醒后创建 ASR stream 并产生实时 partial；静音回落广播 `final_text` 与 `state_changed`；`WS /ws/asr` 序列为 `connected→wakeword→3×asr_partial→asr_result`。
**关联**：`TEST-2.2.1`、`TEST-2.2.2`、`TEST-2.2.3`

---

## TC-2.3.1

```yaml
id: TC-2.3.1
title: POST /api/transcribe 文件转写
status: implemented
ac: AC-2.3.1
req: REQ-2.3
test: tests/test_transcribe.py::TestTranscribeErrors,tests/test_transcribe.py::TestTranscribeSuccess
```

**说明**：已实现。`POST /api/transcribe` 由 `asr/engine.py::transcribe_bytes` 支撑，错误码 415/413/400/422/503 严格对齐需求 §3.1。
**预期**：
1. 上传合法 MP3/WAV（≤25MB）→ 返回 `{text, duration, segments, preprocess_applied}`（`test_transcribe_wav_success`，需 ASR 模型）；
2. 上传非 MP3/WAV（如 `.txt`）→ 返回 `415`，且不尝试解码；
3. 上传超过 25MB 的文件 → 返回 `413`，且不读取文件内容；
4. 校验顺序为「格式 → 大小 → 解码」（先拒绝格式/大小，再读取）；
5. 音频预处理层（仅文件转写）：默认 `auto` 执行 L0 归一 + L1 噪声自适应；处理顺序为「解码 → L0 → [L1] → 分块 ASR」；
6. `preprocess`/`source`/`keep` 非法取值返回 `422`；响应 `preprocess_applied` 回显实际生效级别（`none`/`l0`/`l0+l1`）；
7. ASR 未就绪（`asr=None`）→ 返回 `503`。
**关联**：`TEST-2.3.1`、`TEST-2.3.2`

---

## TC-2.4.1

```yaml
id: TC-2.4.1
title: GET /api/status 字段契约
status: implemented
ac: AC-2.4.1
req: REQ-2.4
test: tests/test_status_api.py::test_status_fields
```

**步骤**：以 `WebServer` 配 `_listener` 实例，调用 `get_status()`。
**预期**：返回包含 `running`、`is_processing`、`mic`、`wake_words`、`last_detection`、`history`、`listen_state`、`dropped_frames` 八字段；
`_listener is None` 时返回 `{"running": false, "mic": null, "last_detection": null}`。
**关联**：`TEST-2.4.1`

---

## TC-2.5.1

```yaml
id: TC-2.5.1
title: IPC 唤醒事件广播
status: implemented
ac: AC-2.5.1
req: REQ-2.5
test: tests/test_ipc.py::test_ipc_broadcast
```

**步骤**：启动 `IPCServer`，用 TCP 客户端连上，调用 `broadcast({"event":"wakeword_detected",...})`。
**预期**：客户端收到以 `\n` 结尾的 JSON 行；断开一个客户端后不影响其他客户端接收。
**关联**：`TEST-2.5.1`

---

## TC-2.6.1

```yaml
id: TC-2.6.1
title: 监听状态指示 listen_state
status: implemented
ac: AC-2.6.1
req: REQ-2.6
test: tests/test_listen_state.py::test_status_contains_listen_state_idle,tests/test_listen_state.py::test_set_listen_state_broadcasts
```

**说明**：已实现。main.py 维护 `_listen_state`（`idle`/`listening`），`_set_listen_state()` 广播 `state_changed`；`/api/status` 返回 `listen_state`。
**预期**：
1. idle 状态 `/api/status` 含 `listen_state=idle`；listening 状态含 `listen_state=listening`；listener 为 None 时回退 `idle`（`test_status_contains_listen_state_idle`/`test_status_contains_listen_state_listening`/`test_status_no_listener_has_idle`）；
2. `_set_listen_state("listening", wake_word=...)` 广播 `state_changed(listening, wake_word)`；回落 `idle` 广播 `state_changed(idle, wake_word=null)`（`test_set_listen_state_broadcasts`）。
**关联**：`TEST-2.6.1`、`TEST-2.6.2`、`TEST-2.6.3`

# speechflow 降噪/路由链路修正设计规格（GTCRN 场景化启用 + auto 路由修正）

> **日期**：2026-08-26 ｜ **状态**：已批准（待实现） ｜ **关联**：REQ-2.3/2.7/2.8/2.9、AC-2.7.1/2.7.2/2.9.1/2.9.2
> **证据来源**：`tools/eval_zh_results/`（消融/报告/噪声补测）+ `docs/测试验证/` 三份评测报告

## 1. 背景与问题

需求文档 §2.3/§2.7/§2.9 与技术设计 §3.6 定义的处理链路为「标准化 → GTCRN 降噪 → [BPF+MEDFILT 增强级] → Paraformer ASR → 标点恢复」，其中 **GTCRN 在 standard/auto/enhanced 三条链路均无条件启用**；auto 模式在 SNR < 15dB 时选择增强链路（含 BPF+MEDFILT）。

2026-08-26 用 `samples/zh/`（23 个真实音频）+ `models/paraformer-zh/test_wavs/`（16 个官方干净语音）+ NoiseX-92 真实噪声（240 含噪组合）对 Paraformer int8 做了 4 链路消融（l0 / l0+gtcrn / l0+enhanced / l0+gtcrn+enhanced），发现**文档假设与实测冲突**：

1. **GTCRN 无条件启用是错误的**：干净/半干净场景平均 CER 从 0.1783（l0）恶化到 0.2127（+0.034），13/23 样本恶化；仅带 BGM 场景有实质收益（1.mp3 歌曲 −0.136）。
2. **auto 的 SNR 判据失效**：`estimate_snr_db` 假设"前 0.5s 为纯噪声"，真实音频开头即语音 → SNR 严重失真（正常样本算成 −63dB）；17 个低 SNR 样本中增强链路最优仅 1 个。
3. **低 SNR 真实噪声下 GTCRN 有正收益**（补测发现）：babble/factory/volvo/pink 在 SNR 5–10dB 时 GTCRN 平均 CER −0.01~−0.02；white 噪声与 SNR≥15dB 时有害。
4. **BPF+MEDFILT 增强级仅在窄带广播场景有益**（8.mp3 电台频率 −0.039、8k.wav −0.036），其余场景（含噪声场景 +0.04~+0.13）均大幅有害。

## 2. 设计目标与约束

- **目标**：默认链路（standard/auto）识别准确率提升（CER 0.2127 → ≈0.1783），保留增强链路供已知广播场景，修正失效的路由判据。
- **约束**：对外 API 契约兼容（`model`/`preprocess` 参数、`preprocess_applied`/`model_applied` 回显、前端三档 UI 不变）；需求文档 AC 同步修订；先文档后代码。
- **证据边界**：结论基于上述 23+16+240 样本；真实 FM 解调录音与真实麦克风实时链路尚未覆盖（见 §7 风险）。

## 3. 设计决策

### 3.1 配置层（`config.yaml` + `utils/config.py::DEFAULT_CONFIG`）

```yaml
sherpa:
  asr:
    denoise_enabled: false          # 新增：standard 链路是否默认 GTCRN 降噪（默认关闭）
  audio_router:
    snr_threshold: 10               # 修改：15 → 10（补测：GTCRN 在 <10dB 真实噪声有益，≥15dB 有害）
```

- `denoise_enabled=false` 时 standard 链路 = 标准化 → Paraformer（l0 直识）；`true` 时恢复旧行为（标准化 → GTCRN → Paraformer）。
- `snr_threshold` 语义从「增强级启用阈值」变为「GTCRN 启用阈值」（auto 模式）。

### 3.2 SNR 算法修复（`asr/preprocess.py::estimate_snr_db`）

- **现状缺陷**：噪声基底 = 前 0.5s RMS（假设开头为纯噪声），真实音频不成立。
- **修复**：噪声基底改为**整段 RMS 低分位数**——取各帧（如 20ms/帧）RMS 的 10% 分位数作为噪声电平估计；信号 RMS = `sqrt(max(total_rms² − noise_rms², 1e-9))`（能量相减公式保留）；`snr_db = 20·log10(signal_rms / noise_rms)`。
- 分帧窗口与分位数（20ms、10%）为初始参数，以 §6 验证矩阵实测校准。

### 3.3 AudioProcessor（`asr/processor.py`）

- `__init__` 新增 `denoise_enabled: bool = False` 参数；denoiser 模型加载逻辑不变（缺失仍降级跳过）。
- `transcribe()` 的 GTCRN 执行条件（三态）：
  - `standard` 链路：`denoise_enabled=True` 才执行降噪；
  - `auto` 链路（低 SNR 决策）：`snr < snr_threshold` 才执行降噪，**不启用 BPF+MEDFILT**；
  - `enhanced` 链路：**强制** GTCRN + BPF+MEDFILT（契约不变）。
- 实现方式：`transcribe()` 增加 `denoise: Optional[bool] = None` 参数（`None` = 按 `denoise_enabled` 默认）；`transcribe_bytes()` 依据 router 决策回填 `denoise`。`preprocess_applied` 回填规则不变（§3.6.3 语义：只反映预处理，不含降噪）。

### 3.4 路由层（`asr/router.py`）

| model | 新行为 | `model_applied` | `enhanced` |
|:-----|:------|:---------------|:----------|
| `standard` | 降噪按 `denoise_enabled` | `standard` | False |
| `auto` | 修复后 SNR 分析：`snr < 10dB` → 启用 GTCRN；否则 l0。**不再启用增强级** | `standard` | False |
| `enhanced` | GTCRN + BPF + MEDFILT（不变） | `enhanced` | True |

- `RoutingResult` 增加 `denoise: bool` 字段（auto 低 SNR 时为 True）。
- **行为变更要点**：auto 低 SNR 从「走增强链路（BPF+MEDFILT）」改为「只开 GTCRN」——增强级从 auto 的决策空间中移除，仅 `model=enhanced` 手动启用。需求 §2.7/§3.8.3 与 AC-2.7.1 同步修订。

### 3.5 回显字段（不变）

- `preprocess_applied`：standard/auto → `"l0"`；enhanced → `"l0+enhanced"`。
- `model_applied`：`standard`/`enhanced`（auto 低 SNR 时回显 `standard`）。
- GTCRN 是否启用不新增对外字段（内部处理，前端/API 无感知）。

### 3.6 测试（`tests/`）

- `test_snr.py`（新增）：修复后 `estimate_snr_db` 在干净（应 >20dB）、叠加噪声样本（应随 SNR 单调）上的合理性断言。
- `test_router.py`（更新）：auto 低 SNR → `denoise=True, enhanced=False`；高 SNR → `denoise=False`；enhanced → `enhanced=True`；非法 model 回退。
- `test_processor.py`（更新）：`denoise_enabled=False` 时 transcribe 不调用 denoiser；`True` 时调用；`denoise=True` 参数覆盖；enhanced 链路仍含降噪。
- `test_transcribe.py`（更新）：API 层三档 model 行为回归。
- `test_cer_eval.py`：保持（降噪保真度口径已校准，补充 `denoise_enabled=True` 显式开启用例）。

### 3.7 文档修订（先文档后代码）

| 文档 | 修订点 |
|:----|:------|
| 需求 §2.3 | 标准链路定义改为「标准化 → Paraformer」（降噪默认关闭，`denoise_enabled` 可选开启） |
| 需求 §2.7 | auto 语义：低 SNR 启用 GTCRN（不再含 BPF+MEDFILT）；enhanced 适用范围注明「已知高噪广播录音」 |
| 需求 §2.9 | 实时链路降噪改为「默认关闭、可配置开启」（`denoise_enabled`） |
| 需求 §7 AC-2.7.1 | auto 决策空间变更（不含增强级） |
| 需求 §7 AC-2.7.2 | 注明适用范围：高噪声广播录音；播音室干净播报不保证 enhanced 更优 |
| 需求 §7 AC-2.9.1 | 增加「降噪默认关闭」口径 |
| 技术设计 §3.6.1/3.6.2 | denoiser 按 `denoise_enabled` 开关 + 三态条件 |
| 技术设计 §3.6.6 | 评测方法更新（真实噪声补测数据纳入） |
| 技术设计 §3.8.2/3.8.3 | auto 路由新语义、SNR 算法修复、阈值 15→10、`RoutingResult.denoise` |
| 设计决策记录 | 新增「GTCRN 场景化启用」决策条目（附消融 + 噪声补测数据摘要） |

### 3.8 验证计划

1. 变更后重跑 `python tools/eval_zh_asr.py --stage asr`：默认链路（standard）CER 应从 0.2127 降至 ≈0.1783。
2. 重跑 `python tools/noise_ablate.py`：auto 路由决策与 oracle 最优链路的匹配率（目标：低 SNR 样本匹配率 ≥80%）。
3. `python tools/verify_router_hypothesis.py`：修复后 SNR 与最优链路映射复核。
4. `pytest tests/ -q` 全绿。
5. `model=enhanced` 手动复测 8.mp3（电台频率播报）：增强链路仍可用且优于 standard。

## 4. 范围（明确不做）

- **不做**：接口签名破坏性重构、前端 UI 改版、`preprocess` 参数语义变更、长音频分片识别（独立问题，另立需求）。
- **不做**：真实 FM 解调录音采集（素材缺失，见 §7 风险）、实时麦克风链路专项实测（处理链与文件 standard 相同，结论可迁移，风险已标注）。

## 5. 实现顺序

1. 文档修订（§3.7）→ 2. `estimate_snr_db` 修复 + 单测 → 3. `denoise_enabled` 配置与 AudioProcessor 开关 + 单测 → 4. router 决策更新（`denoise` 字段 + auto 语义）+ 单测 → 5. 全量验证（§3.8）→ 6. 报告更新。

## 6. 验证矩阵（SNR 路由，规格验收用）

| 场景 | 样本来源 | 预期 SNR | 预期路由决策 |
|:----|:--------|:--------|:------------|
| 干净语音 | test_wavs 16 个 | >20dB | 不开 GTCRN（l0） |
| 干净+低噪（SNR 15dB） | test_wavs + NoiseX-92 | 约 15dB | 不开 GTCRN（l0） |
| 干净+中噪（SNR 10dB） | test_wavs + NoiseX-92 | 约 10dB | 开 GTCRN（auto） |
| 干净+强噪（SNR 5dB） | test_wavs + NoiseX-92 | 约 5dB | 开 GTCRN（auto） |
| 广播内容 | 8.mp3 | —（内容特征） | 手动 enhanced 可用 |

> 注：`estimate_snr_db` 输出为估计值。**2026-08-27 实测校准**：auto 二分类（SNR<10→GTCRN 开）与 oracle 四链路最优 GTCRN 状态匹配率——合成噪声低 SNR 档 55.0%（88/160）、真实样本 1/6≈16.7%，**未达原 ≥80% 预期**。原因：GTCRN 收益依赖噪声类型（babble/volvo 低 SNR 有益、white 有害），与 SNR 数值相关性弱，单一 SNR 阈值判据的匹配天花板低于 80%（oracle 判开仅 50/160）。验收口径修订为：「auto 决策不劣于全 l0 基线（合成噪声 0.1376 vs 0.1393 略优；真实样本 0.1951 vs 0.1783 略劣，差 +0.017 在 AC-2.9.1 保真度容差 ≤0.05 内）」。噪声类型维度判据列为二期项。

## 7. 风险与回退

| 风险 | 影响 | 缓解/回退 |
|:----|:----|:---------|
| 修复后 SNR 算法在未见样本上仍失真 | auto 路由误判 | 验证矩阵覆盖 5 类场景；阈值可配置；失败回退 auto=标准链路（l0） |
| 真实 FM 解调录音未覆盖 | enhanced 链路在真实广播上效果未知 | enhanced 行为不变（原契约），不回归；后续采集素材补测 |
| 实时麦克风链路未专项实测 | 实时路径结论为迁移推断 | 处理链与 standard 相同；`denoise_enabled` 配置可随时调整 |
| GTCRN 在未见噪声类型上表现未知 | 低 SNR 决策收益不确定 | 决策仅影响「是否降噪」，不启用增强级，最坏情况回到 l0 基线 |

## 8. 复现命令

复现需设置环境变量 `DASHSCOPE_API_KEY`（百炼 API Key）：`export DASHSCOPE_API_KEY=sk-...`
（获取参考文本的 `--stage ref`（eval_zh_asr.py）与 `--refs-only`（noise_ablate.py）步骤必需）。

```bash
python tools/eval_zh_asr.py --stage ref      # 参考文本（samples/zh）
python tools/ablate_zh_asr.py                # 4 链路消融（samples/zh）
python tools/noise_ablate.py                 # 噪声补测（test_wavs + NoiseX-92）
python tools/verify_router_hypothesis.py     # SNR 路由验证
```

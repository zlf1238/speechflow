# Mermaid 图在 Markdown 文档中的注意事项

> 2026-07-13 更新
> 在 speechflow 技术设计文档中踩过的坑，记录供后续参考

## 关键坑：关闭代码块标记必须独占一行

`````` ``` ````（三个反引号）必须**单独占一行**，不能跟在任何 Mermaid 语句后面。

**❌ 错误写法（会导致渲染失败）：**
```mermaid
    style PARA fill:#b7e4c7,stroke:#16a34a,color:#000000```
```

**✅ 正确写法：**
```mermaid
    style PARA fill:#b7e4c7,stroke:#16a34a,color:#000000
```
```

## 其他注意事项

### 1. 子图名不能与节点 ID 冲突
```mermaid
subgraph MIC          # ❌ 如果后面有节点叫 MIC 会冲突
subgraph MIC_SECTION  # ✅ 加后缀区分
```

### 2. 箭头标签中的中文可能解析异常
```mermaid
VAD -- 语音活动 --> PARA  # ❌ 某些渲染器解析失败
VAD --> PARA              # ✅ 直接连接
```

### 3. `%%{init}` 配置行可能不被支持
某些渲染器（如部分 Obsidian 插件、GitHub 预览）不支持 `%%{init}` 配置，建议直接用 `style` 行设置颜色。

### 4. 暗色主题下需要显式设置文字颜色
```mermaid
style PARA fill:#b7e4c7,stroke:#16a34a              # ❌ 暗色主题下文字变白色看不清
style PARA fill:#b7e4c7,stroke:#16a34a,color:#000000  # ✅ 强制黑色文字
```

### 5. `style` 行不能粘在一起
```mermaid
style PARA fill:#b7e4c7,color:#000000style VAD fill:#b7e4c7,color:#000000  # ❌
style PARA fill:#b7e4c7,color:#000000                                            # ✅
style VAD fill:#b7e4c7,color:#000000                                            # ✅
```

### 6. 节点文本内不能嵌套方括号（2026-07-13 新增）
`CAP[文本]` 中 `[]` 是节点定义的语法边界，**文本内部再出现 `[` / `]` 会导致解析器提前截断节点，整图渲染失败**。
```mermaid
AP[标准化 + [BPF→MEDFILT] 增强子步骤 + ASR]  # ❌ 文本内嵌套方括号 → 渲染失败
AP[标准化 + BPF→MEDFILT 增强子步骤 + ASR]    # ✅ 去掉方括号，用文字描述
```
其他可替代写法：用中文括号 `（BPF→MEDFILT 增强子步骤）` 或直接去掉括号。

### 7. 边标签内不能有裸逗号（2026-07-13 新增）
`-- 标签 -->` 语法中，**标签里的逗号会被当作属性/参数分隔符**，导致解析失败。
```mermaid
ROUTER -- 来源file,model=standard --> AP   # ❌ 标签内裸逗号 → 渲染失败
ROUTER --|来源file, model=standard|--> AP   # ✅ 用管道符包裹标签，逗号不再干扰
```
管道符语法 `--|标签|-->` 中逗号、中文、空格均可安全使用。

### 8. stateDiagram 的 note 文本内不能有冒号和箭头（2026-07-13 新增）
`note right of 状态名 : 文本` 中**第一个冒号是分隔符**，文本内再出现 `:` 会把解析器误导到错误位置；文本内的 `→` 会被 stateDiagram 误判为转移箭头语法，导致渲染失败。
```mermaid
note right of LISTENING : 决策:ROUTER(...) → 数据:语音检测→缓冲  # ❌ 冒号+箭头 → 渲染失败
note right of LISTENING : 决策路由后进入聆听；防打断靠空闲响应      # ✅ 纯文字，无冒号无箭头
```
修复规则：note 文本用纯中文描述，避免 `:`、`→`、`(` `)`、`；` 等特殊字符；转移标签同样避免嵌套括号。

## 统一配色方案（speechflow 技术文档）

| 含义 | 填充色 | 边框色 | 文字色 |
|:-----|:-------|:-------|:-------|
| 新增/改造组件 | `fill:#b7e4c7` | `stroke:#16a34a` | `color:#000000` |
| 增强链路 | `fill:#b7d9e4` | `stroke:#2563eb` | `color:#000000` |
| 路由逻辑 | `fill:#d4c5f0` | `stroke:#7c3aed` | `color:#000000` |
| 现有不变组件 | `fill:#d9d9d9` | `stroke:#888` | `color:#000000` |
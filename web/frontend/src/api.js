// 真实后端接口封装（web/server.py 提供的 /api/* 与 /ws/*）
// 同源调用：Vite 开发态通过 proxy 转发到 FastAPI（见 vite.config.js）；
// 生产态由 FastAPI 托管构建产物，天然同源，无需额外配置。

async function getJSON(url) {
  const res = await fetch(url, { headers: { Accept: 'application/json' } })
  if (!res.ok) throw new Error(`HTTP ${res.status}`)
  return res.json()
}

// 获取运行状态：running / is_processing / mic / wake_words / last_detection / history / listen_state
export async function fetchStatus() {
  return getJSON('/api/status')
}

// 获取唤醒词列表：[{ name, active }]
export async function fetchWakewords() {
  const d = await getJSON('/api/wakewords')
  return d.wake_words || []
}

// 删除唤醒词（从 keywords.txt 移除）
export async function deleteWakeword(name) {
  const res = await fetch(`/api/wakewords/${encodeURIComponent(name)}`, { method: 'DELETE' })
  if (!res.ok) throw new Error(`HTTP ${res.status}`)
  return res.json()
}

// 启用/停用唤醒词：更新权威状态、同步 keywords.txt 并热加载检测器
export async function toggleWakeword(name, active) {
  const res = await fetch('/api/wakewords/toggle', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name, active: !!active }),
  })
  if (!res.ok) {
    let msg = `HTTP ${res.status}`
    try {
      const d = await res.json()
      msg = d.error || msg
    } catch {}
    throw new Error(msg)
  }
  return res.json()
}

// 添加唤醒词：走 WebSocket /ws/train（文本输入模式）
export function addWakeword(word) {
  return new Promise((resolve, reject) => {
    const proto = location.protocol === 'https:' ? 'wss://' : 'ws://'
    const ws = new WebSocket(proto + location.host + '/ws/train')
    const timer = setTimeout(() => {
      try { ws.close() } catch {}
      reject(new Error('添加超时'))
    }, 15000)
    ws.onopen = () => ws.send(JSON.stringify({ wake_word: word }))
    ws.onmessage = (e) => {
      clearTimeout(timer)
      try {
        resolve(JSON.parse(e.data))
      } catch {
        resolve({ event: 'complete' })
      }
      try { ws.close() } catch {}
    }
    ws.onerror = () => {
      clearTimeout(timer)
      reject(new Error('WebSocket 连接失败'))
    }
  })
}

// 实时转写 WebSocket：/ws/asr（桥接 IPC 的 realtime_text / final_text / asr_result / wakeword_detected）
export function createAsrSocket(handlers) {
  const proto = location.protocol === 'https:' ? 'wss://' : 'ws://'
  const ws = new WebSocket(proto + location.host + '/ws/asr')
  ws.onopen = () => handlers.onOpen && handlers.onOpen()
  ws.onmessage = (e) => {
    try {
      const data = JSON.parse(e.data)
      handlers.onEvent && handlers.onEvent(data)
    } catch {}
  }
  ws.onclose = () => handlers.onClose && handlers.onClose()
  ws.onerror = () => handlers.onError && handlers.onError()
  return ws
}

// 读取当前配置（无 listener 时返回 {}）
export async function fetchConfig() {
  return getJSON('/api/config')
}

// 保存配置（需后端 listener 就绪，否则返回 { success: false }）
export async function saveConfig(cfg) {
  const res = await fetch('/api/config', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(cfg),
  })
  if (!res.ok) {
    let msg = `HTTP ${res.status}`
    try {
      const d = await res.json()
      msg = d.error || msg
    } catch {}
    throw new Error(msg)
  }
  return res.json()
}

// 上传音频文件转写：POST /api/transcribe（multipart/form-data）
// 字段 file 必填，preprocess/model/source/keep/language 可选
// 错误读 res.json().detail（FastAPI HTTPException 标准字段），兼容 .error
export async function transcribeFile(file, opts = {}) {
  const fd = new FormData()
  fd.append('file', file)
  fd.append('source', opts.source || 'web')
  if (opts.preprocess) fd.append('preprocess', opts.preprocess)
  if (opts.model) fd.append('model', opts.model)
  if (opts.keep != null) fd.append('keep', opts.keep ? 'true' : 'false')
  if (opts.language) fd.append('language', opts.language)
  const res = await fetch('/api/transcribe', { method: 'POST', body: fd })
  if (!res.ok) {
    let msg = `HTTP ${res.status}`
    try {
      const d = await res.json()
      msg = d.detail || d.error || msg
    } catch {}
    throw new Error(msg)
  }
  return res.json()
}

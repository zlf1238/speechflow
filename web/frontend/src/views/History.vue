<script setup>
import { ref, onMounted, onUnmounted } from 'vue'
import Icon from '../components/Icon.vue'
import HistoryRow from '../components/HistoryRow.vue'
import { fetchStatus, createAsrSocket } from '../api.js'

const records = ref([]) // 持久化检测历史（来自 /api/status）
const live = ref([]) // 本会话实时/文件转写（来自 /ws/asr）
const connected = ref(true) // 后端连接状态

let ws = null
let pollTimer = null

function fmtTime(ts) {
  if (!ts) return ''
  const d = new Date(ts * 1000)
  const p = (n) => String(n).padStart(2, '0')
  return `${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`
}
function fmtNow() {
  const d = new Date()
  const p = (n) => String(n).padStart(2, '0')
  return `${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`
}

function applyStatus(s) {
  records.value = (s.history || [])
    .slice()
    .reverse()
    .map((r) => ({
      ww: r.wake_word,
      text: `唤醒「${r.wake_word}」`,
      t: fmtTime(r.timestamp),
      ok: !!r.success,
    }))
}

async function load() {
  try {
    const s = await fetchStatus()
    applyStatus(s)
    connected.value = true
  } catch {
    connected.value = false
  }
}

function onEvent(e) {
  if (e.event === 'asr_result' && e.text) {
    live.value.unshift({
      text: e.text,
      ww: e.wake_word || '文件转写',
      t: fmtNow(),
      ok: true,
    })
  }
}

onMounted(() => {
  load()
  pollTimer = setInterval(load, 5000)
  ws = createAsrSocket({ onEvent })
})
onUnmounted(() => {
  if (pollTimer) clearInterval(pollTimer)
  if (ws) {
    try { ws.close() } catch {}
  }
})
</script>

<template>
  <div>
    <div v-if="!connected" class="conn-banner">
      <Icon name="info" :size="13" /> 后端未连接，检测记录暂不可用（本会话转写仍可捕获）
    </div>

    <div class="hist-wrap">
      <div class="card" v-if="live.length">
        <div class="card-title">
          本会话转写 <span class="hint">实时 / 文件转写（页面打开后）</span>
        </div>
        <HistoryRow v-for="(h, i) in live.slice(0, 20)" :key="'l' + i" :h="h" />
      </div>

      <div class="card">
        <div class="card-title">
          唤醒检测记录 <span class="hint">持久化于服务端</span>
        </div>
        <HistoryRow v-for="(h, i) in records" :key="'r' + i" :h="h" />
        <div v-if="!records.length" class="empty">暂无记录</div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.conn-banner {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
  color: var(--warn);
  background: color-mix(in srgb, var(--warn) 12%, transparent);
  border: 1px solid color-mix(in srgb, var(--warn) 30%, transparent);
  padding: 8px 12px;
  border-radius: var(--radius-sm);
  margin-bottom: var(--gap);
}
.card-title .hint {
  font-size: 11px;
  color: var(--text-3);
  text-transform: none;
  letter-spacing: 0;
  font-weight: 400;
}
.empty {
  color: var(--text-3);
  font-size: 13px;
  padding: 20px 4px;
  text-align: center;
}
.hist-wrap {
  display: grid;
  gap: var(--gap);
}
@media (min-width: 1100px) {
  .hist-wrap {
    grid-template-columns: 1fr 1fr;
    align-items: start;
  }
}
</style>

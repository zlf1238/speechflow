<script setup>
import { ref, onMounted, onUnmounted } from 'vue'
import Icon from '../components/Icon.vue'
import LiveCard from '../components/LiveCard.vue'
import HistoryRow from '../components/HistoryRow.vue'
import { createAsrSocket } from '../api.js'

const connected = ref(false)
const listening = ref(false)
const liveText = ref('')
const ww = ref('待命中')
const session = ref([]) // 本会话转写：{ text, ww, t, ok }

let ws = null
let closed = false
let reconnectTimer = null

function fmtNow() {
  const d = new Date()
  const p = (n) => String(n).padStart(2, '0')
  return `${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`
}

function onEvent(e) {
  if (e.event === 'connected') {
    connected.value = true
    return
  }
  if (e.event === 'wakeword') {
    listening.value = true
    ww.value = e.wake_word || '聆听中'
    liveText.value = ''
    return
  }
  if (e.event === 'asr_partial') {
    listening.value = true
    liveText.value = e.text || ''
    if (e.wake_word) ww.value = e.wake_word
    return
  }
  if (e.event === 'asr_result') {
    if (e.text) {
      session.value.unshift({
        text: e.text,
        ww: e.wake_word || '文件转写',
        t: fmtNow(),
        ok: true,
      })
    }
    liveText.value = ''
    if (!e.wake_word) listening.value = false // 文件转写结束回到待命
    return
  }
}

function connect() {
  closed = false
  ws = createAsrSocket({
    onOpen: () => {
      connected.value = true
    },
    onEvent,
    onClose: () => {
      connected.value = false
      if (!closed) reconnectTimer = setTimeout(connect, 3000)
    },
    onError: () => {
      connected.value = false
    },
  })
}

function copyLive() {
  if (navigator.clipboard && liveText.value) {
    navigator.clipboard.writeText(liveText.value)
  }
}
function clearLive() {
  liveText.value = ''
  session.value = []
}

onMounted(connect)
onUnmounted(() => {
  closed = true
  if (reconnectTimer) clearTimeout(reconnectTimer)
  if (ws) {
    try { ws.close() } catch {}
  }
})
</script>

<template>
  <div class="live-wrap">
    <LiveCard :text="liveText" :listening="listening" :ww="ww">
      <template #actions>
        <div class="actions">
          <span class="conn" :class="{ on: connected }">
            <i class="c-dot"></i>{{ connected ? '已连接' : '未连接' }}
          </span>
          <button class="btn ghost" @click="copyLive">复制</button>
          <button class="btn ghost" @click="clearLive">清空</button>
        </div>
      </template>
    </LiveCard>

    <div class="card">
      <div class="card-title">
        <span class="ct"><Icon name="history" :size="15" /> 本轮识别记录</span>
      </div>
      <HistoryRow v-for="(h, i) in session.slice(0, 6)" :key="i" :h="h" />
      <div v-if="!session.length" class="empty">暂无记录</div>
    </div>
  </div>
</template>

<style scoped>
.actions {
  display: flex;
  gap: 8px;
  align-items: center;
}
.conn {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-size: 12px;
  color: var(--text-3);
  margin-right: 2px;
}
.conn .c-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--err);
}
.conn.on {
  color: var(--ok);
}
.conn.on .c-dot {
  background: var(--ok);
  box-shadow: 0 0 6px var(--ok);
}
.ct {
  display: inline-flex;
  align-items: center;
  gap: 7px;
}
.empty {
  color: var(--text-3);
  font-size: 13px;
  padding: 20px 4px;
  text-align: center;
}
.live-wrap {
  display: grid;
  gap: var(--gap);
}
@media (min-width: 1100px) {
  .live-wrap {
    grid-template-columns: 1.5fr 1fr;
    align-items: start;
  }
}
</style>

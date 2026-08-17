<script setup>
import { ref, inject, onMounted, onUnmounted } from 'vue'

import Icon from '../components/Icon.vue'
import StatCard from '../components/StatCard.vue'
import LiveCard from '../components/LiveCard.vue'
import WakeWordCard from '../components/WakeWordCard.vue'
import HistoryRow from '../components/HistoryRow.vue'
import { fetchStatus } from '../api.js'

const activeView = inject('activeView')
function goWake() {
  activeView.value = 'wakewords'
}

const connected = ref(false) // 后端连接状态（仅显示真实数据）
const running = ref(false)
const mic = ref(false)
const listenState = ref('idle')
const wakeList = ref([]) // 卡片形态：{ name, py, hits, on }
const historyRows = ref([]) // HistoryRow 形态：{ text, ww, t, ok }
const rawHistory = ref([]) // 原始检测记录（含时间戳，用于今日统计）

function fmtTime(ts) {
  if (!ts) return ''
  const d = new Date(ts * 1000)
  const p = (n) => String(n).padStart(2, '0')
  return `${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`
}
function isToday(ts) {
  if (!ts) return false
  const d = new Date(ts * 1000)
  const n = new Date()
  return (
    d.getFullYear() === n.getFullYear() &&
    d.getMonth() === n.getMonth() &&
    d.getDate() === n.getDate()
  )
}

function applyStatus(s) {
  running.value = !!s.running
  mic.value = !!s.mic
  listenState.value = s.listen_state || 'idle'
  rawHistory.value = s.history || []

  // 唤醒词：真实数据只有 { name, active }，补全卡片所需字段
  wakeList.value = (s.wake_words || []).map((w) => ({
    name: w.name,
    py: '',
    hits: null,
    on: !!w.active,
  }))

  // 检测历史 → HistoryRow 形态（最新在前）
  historyRows.value = rawHistory.value.slice().reverse().map((r) => ({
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
  } catch (e) {
    connected.value = false
  }
}

onMounted(load)
const timer = setInterval(load, 5000)
onUnmounted(() => clearInterval(timer))

const activeCount = () => wakeList.value.filter((w) => w.on).length
const todayCount = () => rawHistory.value.filter((r) => isToday(r.timestamp)).length
</script>

<template>
  <div>
    <div v-if="!connected" class="conn-banner">
      <Icon name="info" :size="13" /> 后端未连接，正在尝试重连…
    </div>

    <div class="grid-stats">
      <StatCard
        label="系统状态"
        :value="running ? '运行中' : '未运行'"
        :trend="listenState === 'listening' ? '正在聆听…' : '待命中'"
      />
      <StatCard label="唤醒词" :value="wakeList.length + ' 个'" :trend="`已激活 ${activeCount()} 个`" />
      <StatCard label="今日唤醒" :value="todayCount() + ' 次'" :trend="`累计 ${rawHistory.length} 次`" />
      <StatCard
        label="麦克风"
        :value="mic ? '已连接' : '未连接'"
        :trend="mic ? '输入电平正常' : '无音频输入'"
      />
    </div>

    <div class="two-col">
      <LiveCard
        :text="''"
        :listening="listenState === 'listening'"
        :ww="listenState === 'listening' ? (rawHistory[0] && rawHistory[0].wake_word) || '聆听中' : '待命中'"
      />

      <div class="card">
        <div class="card-title">
          <span class="ct"><Icon name="mic" :size="15" /> 唤醒词</span>
          <span class="link" @click="goWake">管理 →</span>
        </div>
        <div class="ww-grid">
          <WakeWordCard v-for="w in wakeList.slice(0, 4)" :key="w.name" :ww="w" />
        </div>
        <div v-if="!wakeList.length" class="empty">暂无唤醒词</div>
      </div>
    </div>

    <div class="card" style="margin-top: var(--gap)">
      <div class="card-title">
        <span class="ct"><Icon name="history" :size="15" /> 最近唤醒</span>
      </div>
      <HistoryRow v-for="h in historyRows.slice(0, 4)" :key="h.t + h.ww" :h="h" />
      <div v-if="!historyRows.length" class="empty">暂无记录</div>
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
.ww-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
  gap: 12px;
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
</style>

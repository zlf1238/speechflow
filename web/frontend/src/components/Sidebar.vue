<script setup>
import { inject, ref, onMounted, onUnmounted } from 'vue'
import Icon from './Icon.vue'
import { fetchStatus } from '../api.js'

const activeView = inject('activeView')

const nav = [
  { key: 'dashboard', icon: 'dashboard', label: '仪表盘' },
  { key: 'wakewords', icon: 'mic', label: '唤醒词' },
  { key: 'live', icon: 'waveform', label: '实时转写' },
  { key: 'history', icon: 'history', label: '记录' },
  { key: 'settings', icon: 'settings', label: '设置' },
]

const running = ref(false)
const mic = ref(false)
let timer = null

async function load() {
  try {
    const s = await fetchStatus()
    running.value = !!s.running
    mic.value = !!s.mic
  } catch {}
}

function go(v) {
  activeView.value = v
}

onMounted(() => {
  load()
  timer = setInterval(load, 5000)
})
onUnmounted(() => {
  if (timer) clearInterval(timer)
})
</script>

<template>
  <aside class="sidebar">
    <div class="brand">
      <div class="logo"><Icon name="mic" :size="18" /></div>
      <span class="name">智能语音控制台</span>
      <span class="ver">v0.3β</span>
    </div>

    <nav class="nav">
      <div
        v-for="item in nav"
        :key="item.key"
        class="nav-item"
        :class="{ active: activeView === item.key }"
        @click="go(item.key)"
      >
        <span class="ico"><Icon :name="item.icon" :size="17" /></span>{{ item.label }}
      </div>
    </nav>

    <div class="nav-spacer"></div>

    <div class="side-foot">
      <div class="mini-status">
        <span class="mini-dot" :class="{ off: !running }"></span>
        {{ running ? '引擎运行中' : '引擎未运行' }} · {{ mic ? '麦克风已连接' : '麦克风未连接' }}
      </div>
    </div>
  </aside>
</template>

<style scoped>
.sidebar {
  width: var(--sidebar-w);
  flex-shrink: 0;
  background: var(--bg-soft);
  border-right: 1px solid var(--border);
  display: flex;
  flex-direction: column;
  padding: 18px 14px;
}
.brand {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 6px 8px 18px;
}
.logo {
  width: 34px;
  height: 34px;
  border-radius: 10px;
  background: var(--accent-grad);
  display: grid;
  place-items: center;
  color: #06121a;
  box-shadow: 0 4px 14px rgba(34, 211, 238, 0.35);
}
.name {
  font-size: 16px;
  font-weight: 700;
  letter-spacing: 0.3px;
}
.ver {
  font-size: 10px;
  color: var(--text-3);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 1px 6px;
  margin-left: 2px;
}
.nav {
  display: flex;
  flex-direction: column;
  gap: 4px;
  margin-top: 6px;
}
.nav-item {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 10px 12px;
  border-radius: var(--radius-sm);
  color: var(--text-2);
  font-size: 14px;
  font-weight: 500;
  cursor: pointer;
  transition: all 0.18s;
  user-select: none;
}
.nav-item .ico {
  width: 18px;
  display: inline-flex;
  color: var(--text-3);
}
.nav-item:hover .ico {
  color: var(--text);
}
.nav-item.active .ico {
  color: var(--accent);
}
.nav-item:hover {
  background: var(--surface);
  color: var(--text);
}
.nav-item.active {
  background: var(--surface-2);
  color: var(--text);
  box-shadow: inset 3px 0 0 var(--accent);
}
.nav-spacer {
  flex: 1;
}
.side-foot {
  border-top: 1px solid var(--border);
  padding-top: 14px;
}
.mini-status {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 12px;
  color: var(--text-2);
  padding: 4px 8px;
}
.mini-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--ok);
  box-shadow: 0 0 8px var(--ok);
}
.mini-dot.off {
  background: var(--border-strong);
  box-shadow: none;
}
</style>

<script setup>
import { ref, onMounted, onUnmounted } from 'vue'
import Icon from '../components/Icon.vue'
import WakeWordCard from '../components/WakeWordCard.vue'
import { fetchWakewords, deleteWakeword, addWakeword, toggleWakeword } from '../api.js'

const list = ref([])
const connected = ref(true)
const msg = ref('')
const msgType = ref('')

let pollTimer = null

async function load() {
  try {
    const wws = await fetchWakewords()
    list.value = wws.map((w) => ({ name: w.name, py: '', hits: null, on: !!w.active }))
    connected.value = true
  } catch {
    connected.value = false
  }
}

function flash(text, type) {
  msg.value = text
  msgType.value = type
  setTimeout(() => {
    if (msg.value === text) msg.value = ''
  }, 3000)
}

async function toggleWw(w, on) {
  // 以服务端状态为准：调用启停接口后重新拉取列表
  try {
    const r = await toggleWakeword(w.name, on)
    if (r && r.success) {
      flash(`「${w.name}」已${on ? '启用' : '停用'}`, 'ok')
    } else {
      flash((r && r.error) || '操作失败', 'err')
    }
  } catch (e) {
    flash('操作失败：' + (e.message || '后端未连接'), 'err')
  } finally {
    load()
  }
}

async function deleteWw(w) {
  const ok = window.confirm(`确定删除唤醒词「${w.name}」？`)
  if (!ok) return
  try {
    const r = await deleteWakeword(w.name)
    if (r && r.success) {
      flash(`已删除「${w.name}」`, 'ok')
    } else {
      flash((r && r.error) || '删除失败', 'err')
    }
  } catch (e) {
    flash('删除失败：' + (e.message || '后端未连接'), 'err')
  } finally {
    load()
  }
}

async function addWw() {
  const name = window.prompt('输入要添加的唤醒词（如：你好助手）')
  if (!name || !name.trim()) return
  try {
    const r = await addWakeword(name.trim())
    list.value.unshift({ name: name.trim(), py: '', hits: null, on: true })
    flash((r && r.message) || `已添加「${name.trim()}」`, 'ok')
  } catch (e) {
    flash('添加失败：' + (e.message || '后端未连接'), 'err')
  }
}

onMounted(() => {
  load()
  pollTimer = setInterval(load, 5000)
})
onUnmounted(() => {
  if (pollTimer) clearInterval(pollTimer)
})
</script>

<template>
  <div class="card">
    <div v-if="!connected" class="conn-banner">
      <Icon name="info" :size="13" /> 后端未连接，正在尝试重连…
    </div>

    <div class="card-title">
      唤醒词管理 <span class="hint">点击开关启停，删除即从词库移除</span>
    </div>

    <div class="ww-grid">
      <WakeWordCard
        v-for="w in list"
        :key="w.name"
        :ww="w"
        show-delete
        @toggle="toggleWw"
        @delete="deleteWw"
      />
    </div>

    <div class="add-tile" @click="addWw">
      <span class="plus"><Icon name="plus" :size="18" /></span> 添加唤醒词
    </div>

    <div v-if="msg" class="msg" :class="msgType">{{ msg }}</div>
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
.ww-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
  gap: 12px;
}
.add-tile {
  border: 1px dashed var(--border-strong);
  border-radius: var(--radius-sm);
  display: grid;
  place-items: center;
  min-height: 92px;
  color: var(--text-3);
  cursor: pointer;
  font-size: 13px;
  gap: 6px;
  transition: all 0.18s;
  margin-top: 12px;
}
.add-tile:hover {
  color: var(--accent);
  border-color: var(--accent);
  background: color-mix(in srgb, var(--accent) 6%, transparent);
}
.plus {
  font-size: 20px;
}
.msg {
  font-size: 13px;
  margin-top: 12px;
}
.msg.ok {
  color: var(--ok);
}
.msg.err {
  color: var(--err);
}
</style>

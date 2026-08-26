<script setup>
import { ref, computed, onMounted, onUnmounted } from 'vue'
import Icon from '../components/Icon.vue'
import LiveCard from '../components/LiveCard.vue'
import WakeWordCard from '../components/WakeWordCard.vue'
import TranscribeCard from '../components/TranscribeCard.vue'
import HistoryRow from '../components/HistoryRow.vue'
import ConfirmDialog from '../components/ConfirmDialog.vue'
import PromptDialog from '../components/PromptDialog.vue'
import {
  fetchStatus,
  fetchConfig,
  saveConfig,
  toggleWakeword,
  deleteWakeword,
  addWakeword,
  createAsrSocket,
} from '../api.js'

/* ───────── 状态：后端连接 / 运行状态 ───────── */
const statusConnected = ref(false)
const running = ref(false)
const mic = ref(false)
const listenState = ref('idle')
const wwList = ref([]) // 唤醒词（来自 /api/status.wake_words）：{ name, py, hits, on }
const rawHistory = ref([]) // 检测历史（含识别内容 text）

/* ───────── 状态轮询（3s，含识别内容） ───────── */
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
  wwList.value = (s.wake_words || []).map((w) => ({
    name: w.name,
    py: '',
    hits: null,
    on: !!w.active,
  }))
}
async function loadStatus() {
  try {
    const s = await fetchStatus()
    applyStatus(s)
    statusConnected.value = true
  } catch {
    statusConnected.value = false
  }
}

/* ───────── 识别记录：最近唤醒 + 识别到的内容 ───────── */
const historyRows = computed(() =>
  rawHistory.value
    .slice()
    .reverse()
    .map((r) => ({
      ww: r.wake_word,
      text: r.text ? r.text : `唤醒「${r.wake_word}」`,
      t: fmtTime(r.timestamp),
      ok: !!r.success,
    }))
)
const activeCount = () => wwList.value.filter((w) => w.on).length
const todayCount = () => rawHistory.value.filter((r) => isToday(r.timestamp)).length

/* ───────── 实时转写 WebSocket（修复：仪表盘此前未连 WS） ───────── */
const wsConnected = ref(false)
const listening = ref(false)
const liveText = ref('')
const ww = ref('待命中')

let ws = null
let closed = false
let reconnectTimer = null

function onEvent(e) {
  if (e.event === 'connected') {
    wsConnected.value = true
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
    liveText.value = ''
    if (!e.wake_word) listening.value = false // 文件转写结束 → 回到待命
    return
  }
}
function connect() {
  closed = false
  ws = createAsrSocket({
    onOpen: () => {
      wsConnected.value = true
    },
    onEvent,
    onClose: () => {
      wsConnected.value = false
      if (!closed) reconnectTimer = setTimeout(connect, 3000)
    },
    onError: () => {
      wsConnected.value = false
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
}

/* ───────── 唤醒词管理 ───────── */
const wwMsg = ref('')
const wwMsgType = ref('')
const delTarget = ref(null) // 待删除的唤醒词，非空时显示确认弹框
const delLoading = ref(false)
const showAdd = ref(false) // 添加唤醒词输入弹框
function flash(text, type) {
  wwMsg.value = text
  wwMsgType.value = type
  setTimeout(() => {
    if (wwMsg.value === text) wwMsg.value = ''
  }, 3000)
}
async function toggleWw(w, on) {
  try {
    const r = await toggleWakeword(w.name, on)
    if (r && r.success) flash(`「${w.name}」已${on ? '启用' : '停用'}`, 'ok')
    else flash((r && r.error) || '操作失败', 'err')
  } catch (e) {
    flash('操作失败：' + (e.message || '后端未连接'), 'err')
  } finally {
    loadStatus()
  }
}
async function deleteWw(w) {
  // 弹出暗色确认框，不再使用原生 window.confirm
  delTarget.value = w
}
async function doDelete() {
  const w = delTarget.value
  if (!w || delLoading.value) return
  delLoading.value = true
  try {
    const r = await deleteWakeword(w.name)
    if (r && r.success) flash(`已删除「${w.name}」`, 'ok')
    else flash((r && r.error) || '删除失败', 'err')
  } catch (e) {
    flash('删除失败：' + (e.message || '后端未连接'), 'err')
  } finally {
    delLoading.value = false
    delTarget.value = null
    loadStatus()
  }
}
async function addWw() {
  // 弹出暗色输入框，不再使用原生 window.prompt
  showAdd.value = true
}
async function doAdd(name) {
  try {
    const r = await addWakeword(name)
    flash((r && r.message) || `已添加「${name}」`, 'ok')
  } catch (e) {
    flash('添加失败：' + (e.message || '后端未连接'), 'err')
  } finally {
    loadStatus()
  }
}

/* ───────── 设置（默认折叠） ───────── */
const settingsOpen = ref(false)
const cfgMic = ref('Realtek HD Audio (默认)')
const cfgLang = ref('中文')
const cfgSensitivity = ref(6)
const cfgAutosave = ref('开启')
// 4 项可配置参数（§5：wake_word.* / buffer.pre_trigger_seconds）
const cfgMaxListening = ref(15)
const cfgSilenceFallback = ref(2)
const cfgCooldown = ref(3)
const cfgPreTrigger = ref(3)
const cfgSaving = ref(false)
const cfgMsg = ref('')
const cfgMsgType = ref('')
const langOpts = ['中文', 'English', '中英混合']
const saveOpts = ['开启', '关闭']
const micOpts = ['Realtek HD Audio (默认)', 'USB 麦克风', '蓝牙耳机']

async function loadConfig() {
  try {
    const cfg = await fetchConfig()
    if (cfg && typeof cfg === 'object') {
      if (cfg.language) cfgLang.value = cfg.language
      if (cfg.sensitivity != null) cfgSensitivity.value = Number(cfg.sensitivity)
      if (cfg.autosave != null) cfgAutosave.value = cfg.autosave ? '开启' : '关闭'
      if (cfg.microphone) cfgMic.value = cfg.microphone
      // 4 项可配置参数
      if (cfg.wake_word?.max_listening_seconds != null) cfgMaxListening.value = Number(cfg.wake_word.max_listening_seconds)
      if (cfg.wake_word?.silence_fallback_seconds != null) cfgSilenceFallback.value = Number(cfg.wake_word.silence_fallback_seconds)
      if (cfg.wake_word?.cooldown_seconds != null) cfgCooldown.value = Number(cfg.wake_word.cooldown_seconds)
      if (cfg.buffer?.pre_trigger_seconds != null) cfgPreTrigger.value = Number(cfg.buffer.pre_trigger_seconds)
    }
  } catch {
    /* 无 listener 时使用默认值 */
  }
}
async function saveCfg() {
  cfgSaving.value = true
  cfgMsg.value = ''
  const payload = {
    language: cfgLang.value,
    sensitivity: Number(cfgSensitivity.value),
    autosave: cfgAutosave.value === '开启',
    microphone: cfgMic.value,
    // 4 项可配置参数（嵌套键，后端白名单 deep-merge 接受 wake_word/buffer）
    wake_word: {
      max_listening_seconds: Number(cfgMaxListening.value),
      silence_fallback_seconds: Number(cfgSilenceFallback.value),
      cooldown_seconds: Number(cfgCooldown.value),
    },
    buffer: {
      pre_trigger_seconds: Number(cfgPreTrigger.value),
    },
  }
  try {
    const r = await saveConfig(payload)
    if (r && r.success) {
      cfgMsg.value = '设置已保存'
      cfgMsgType.value = 'ok'
    } else {
      cfgMsg.value = (r && r.error) || '保存失败'
      cfgMsgType.value = 'err'
    }
  } catch (e) {
    cfgMsg.value = '保存失败：' + (e.message || '后端未连接')
    cfgMsgType.value = 'err'
  } finally {
    cfgSaving.value = false
  }
}

/* ───────── 生命周期 ───────── */
let statusTimer = null
onMounted(() => {
  loadStatus()
  loadConfig()
  connect()
  statusTimer = setInterval(loadStatus, 3000)
})
onUnmounted(() => {
  if (statusTimer) clearInterval(statusTimer)
  closed = true
  if (reconnectTimer) clearTimeout(reconnectTimer)
  if (ws) {
    try { ws.close() } catch {}
  }
})
</script>

<template>
  <div class="home">
    <div v-if="!statusConnected" class="conn-banner">
      <Icon name="info" :size="13" /> 后端未连接，正在尝试重连…
    </div>

    <!-- 状态条（窄、低密度） -->
    <div class="statusbar">
      <span class="pill" :class="running ? 'run' : ''">
        <i class="d"></i>{{ running ? '运行中' : '未运行' }}
      </span>
      <span class="pill" :class="listenState === 'listening' ? 'live' : ''">
        <i class="d"></i>{{ listenState === 'listening' ? '正在聆听' : '待命' }}
      </span>
      <span class="pill">唤醒词 {{ wwList.length }} 个 · 已激活 {{ activeCount() }}</span>
      <span class="pill">今日唤醒 {{ todayCount() }} 次</span>
      <span class="pill" :class="mic ? 'run' : ''">
        <i class="d"></i>麦克风 {{ mic ? '已连接' : '未连接' }}
      </span>
    </div>

    <!-- 实时转写（全宽） -->
    <LiveCard :text="liveText" :listening="listening" :ww="ww">
      <template #actions>
        <div class="actions">
          <span class="conn" :class="{ on: wsConnected }">
            <i class="c-dot"></i>{{ wsConnected ? '已连接' : '未连接' }}
          </span>
          <button class="btn ghost" @click="copyLive">复制</button>
          <button class="btn ghost" @click="clearLive">清空</button>
        </div>
      </template>
    </LiveCard>

    <!-- 上传音频识别（全宽，置于实时转写之后） -->
    <TranscribeCard />

    <!-- 唤醒词管理（全宽紧凑网格） -->
    <div class="card ww-section">
      <div class="card-title">
        <span class="ct"><Icon name="mic" :size="15" /> 唤醒词管理</span>
        <span class="hint">点击开关启停，删除即从词库移除</span>
      </div>
      <div class="ww-grid">
        <WakeWordCard
          v-for="w in wwList"
          :key="w.name"
          :ww="w"
          show-delete
          @toggle="toggleWw"
          @delete="deleteWw"
        />
        <button class="add-chip" @click="addWw">
          <Icon name="plus" :size="14" /> 添加唤醒词
        </button>
      </div>
      <div v-if="wwMsg" class="msg" :class="wwMsgType">{{ wwMsg }}</div>
    </div>

    <!-- 识别记录：最近唤醒 + 识别到的内容 -->
    <div class="card" style="margin-top: var(--gap)">
      <div class="card-title">
        <span class="ct"><Icon name="history" :size="15" /> 识别记录</span>
        <span class="hint">最近唤醒及识别到的内容</span>
      </div>
      <HistoryRow v-for="h in historyRows.slice(0, 8)" :key="h.t + h.ww + h.text" :h="h" />
      <div v-if="!historyRows.length" class="empty">暂无记录</div>
    </div>

    <!-- 设置（默认折叠，置于底部） -->
    <div class="card" style="margin-top: var(--gap)">
      <div class="card-title clickable" @click="settingsOpen = !settingsOpen">
        <span class="ct"><Icon name="settings" :size="15" /> 系统设置</span>
        <span class="caret" :class="{ open: settingsOpen }"></span>
      </div>
      <div class="cfg" v-show="settingsOpen">
        <div class="field">
          <label>麦克风设备</label>
          <select v-model="cfgMic">
            <option v-for="m in micOpts" :key="m" :value="m">{{ m }}</option>
          </select>
        </div>
        <div class="field">
          <label>识别语言</label>
          <div class="seg">
            <button v-for="l in langOpts" :key="l" :class="{ on: cfgLang === l }" @click="cfgLang = l">
              {{ l }}
            </button>
          </div>
        </div>
        <div class="field">
          <label>唤醒灵敏度（{{ cfgSensitivity }}）</label>
          <input type="range" min="1" max="10" v-model.number="cfgSensitivity" />
        </div>
        <div class="field">
          <label>聆听超时（{{ cfgMaxListening }}s）</label>
          <input type="range" min="5" max="60" step="1" v-model.number="cfgMaxListening" />
          <div class="hint">说话超过此时长强制结束，防背景持续人声（电视/收音机）导致永不回落</div>
        </div>
        <div class="field">
          <label>静音回落（{{ cfgSilenceFallback }}s）</label>
          <input type="range" min="0.5" max="5" step="0.5" v-model.number="cfgSilenceFallback" />
          <div class="hint">静音多久判定说话结束，越小回落越快、越易误截断</div>
        </div>
        <div class="field">
          <label>唤醒冷却期（{{ cfgCooldown }}s）</label>
          <input type="range" min="0" max="10" step="1" v-model.number="cfgCooldown" />
          <div class="hint">唤醒后忽略重复唤醒的时长，0 表示不启用</div>
        </div>
        <div class="field">
          <label>唤醒前缓冲（{{ cfgPreTrigger }}s）</label>
          <input type="range" min="1" max="10" step="1" v-model.number="cfgPreTrigger" />
          <div class="hint">唤醒前保留多少音频送给识别，为开头补字</div>
        </div>
        <div class="field">
          <label>自动保存转写文件</label>
          <div class="seg">
            <button v-for="s in saveOpts" :key="s" :class="{ on: cfgAutosave === s }" @click="cfgAutosave = s">
              {{ s }}
            </button>
          </div>
        </div>
        <div class="foot">
          <button class="btn primary" :disabled="cfgSaving" @click="saveCfg">
            {{ cfgSaving ? '保存中…' : '保存设置' }}
          </button>
          <span v-if="cfgMsg" class="msg" :class="cfgMsgType">{{ cfgMsg }}</span>
        </div>
      </div>
    </div>
  </div>

  <!-- 删除唤醒词确认弹框 -->
  <ConfirmDialog
    :visible="!!delTarget"
    title="删除唤醒词"
    :message="delTarget ? `确定删除唤醒词「${delTarget.name}」？删除后该词将不再被引擎识别。` : ''"
    confirm-text="删除"
    :loading="delLoading"
    @confirm="doDelete"
    @cancel="delTarget = null"
    @update:visible="(v) => { if (!v) delTarget = null }"
  />

  <!-- 添加唤醒词输入弹框 -->
  <PromptDialog
    :visible="showAdd"
    title="添加唤醒词"
    placeholder="输入唤醒词，如：你好助手"
    confirm-text="添加"
    @submit="doAdd"
    @cancel="showAdd = false"
    @update:visible="(v) => { if (!v) showAdd = false }"
  />
</template>

<style scoped>
.home {
  display: block;
}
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
.ct {
  display: inline-flex;
  align-items: center;
  gap: 7px;
}
.hint {
  font-size: 11px;
  color: var(--text-3);
  font-weight: 400;
  text-transform: none;
  letter-spacing: 0;
}
.statusbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px;
  margin-bottom: var(--gap);
}
.ww-section {
  margin-top: var(--gap);
}
.ww-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(150px, 1fr));
  gap: 12px;
}
.add-chip {
  border: 1px dashed var(--border-strong);
  border-radius: var(--radius-sm);
  background: transparent;
  color: var(--text-3);
  font-size: 13px;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  min-height: 76px;
  transition: all 0.18s;
}
.add-chip:hover {
  color: var(--accent);
  border-color: var(--accent);
  background: color-mix(in srgb, var(--accent) 6%, transparent);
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
.cfg {
  max-width: 720px;
}
.field {
  margin-bottom: 18px;
}
.field label {
  display: block;
  font-size: 13px;
  color: var(--text-2);
  margin-bottom: 7px;
  font-weight: 500;
}
.field select,
.field input[type='range'] {
  width: 100%;
}
.field select {
  padding: 10px 13px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border);
  background: var(--surface-2);
  color: var(--text);
  font-size: 14px;
  outline: none;
}
.field input[type='range'] {
  accent-color: var(--accent);
}
.seg {
  display: inline-flex;
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  overflow: hidden;
}
.seg button {
  padding: 8px 16px;
  background: var(--surface-2);
  color: var(--text-2);
  border: none;
  font-size: 13px;
  cursor: pointer;
}
.seg button.on {
  background: var(--accent);
  color: #06121a;
  font-weight: 600;
}
.foot {
  display: flex;
  align-items: center;
  gap: 14px;
  margin-top: 8px;
}
.card-title.clickable {
  cursor: pointer;
  user-select: none;
}
.caret {
  width: 9px;
  height: 9px;
  border-right: 2px solid var(--text-3);
  border-bottom: 2px solid var(--text-3);
  transform: rotate(45deg);
  transition: transform 0.2s;
  margin-right: 4px;
}
.caret.open {
  transform: rotate(-135deg);
}
</style>

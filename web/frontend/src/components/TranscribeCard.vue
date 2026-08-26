<script setup>
import { ref, computed } from 'vue'
import Icon from './Icon.vue'
import { transcribeFile } from '../api.js'

// 约束：仅 MP3 / WAV，单文件 ≤ 25MB（与后端 web/server.py 校验一致）
const MAX_SIZE = 25 * 1024 * 1024
const ALLOWED_EXT = ['wav', 'mp3']

const file = ref(null)
const audioUrl = ref('') // 本地试听地址，URL.createObjectURL 生成
const audioEl = ref(null)
const isPlaying = ref(false)
const currentTime = ref(0)
const duration = ref(0)
const scrubbing = ref(false) // 拖动进度条时暂停跟随播放进度
const dragOver = ref(false)
const error = ref('')
const loading = ref(false)
const result = ref(null)
const advanced = ref(false)
const preprocess = ref('auto')
const model = ref('auto')
const keep = ref(false)
const copied = ref(false)
const fileInput = ref(null)

// §3.5 收窄：l0/l0l1 已废弃（后端会 422），仅 auto/none
const preprocessOpts = ['auto', 'none']
// AC-2.7.2：模型档位 auto/standard/enhanced（与后端 VALID_MODEL 一致）
const modelOpts = ['auto', 'standard', 'enhanced']

function extOf(name) {
  const i = name.lastIndexOf('.')
  return i >= 0 ? name.slice(i + 1).toLowerCase() : ''
}

// 选择/拖入文件后做前端兜底校验（后端仍按 格式→大小→解码 顺序校验）
function setFile(f) {
  error.value = ''
  result.value = null
  copied.value = false
  revokeAudio()
  const ext = extOf(f.name)
  if (!ALLOWED_EXT.includes(ext)) {
    error.value = '格式仅支持 MP3 / WAV'
    file.value = null
    return
  }
  if (f.size > MAX_SIZE) {
    error.value = '文件超过 25MB 上限'
    file.value = null
    return
  }
  file.value = f
  // 生成本地播放地址，选择后即可试听
  audioUrl.value = URL.createObjectURL(f)
}

// 释放本地播放地址，避免内存泄漏
function revokeAudio() {
  if (audioUrl.value) {
    const a = audioEl.value
    if (a && !a.paused) a.pause()
    URL.revokeObjectURL(audioUrl.value)
    audioUrl.value = ''
  }
  isPlaying.value = false
  currentTime.value = 0
  duration.value = 0
}

// ---- 试听播放器 ----
function togglePlay() {
  const a = audioEl.value
  if (!a) return
  if (a.paused) {
    a.play().catch(() => {})
  } else {
    a.pause()
  }
}

function onPlay() {
  isPlaying.value = true
}

function onPause() {
  isPlaying.value = false
}

function onMeta() {
  const a = audioEl.value
  if (a) duration.value = a.duration || 0
}

function onTime() {
  const a = audioEl.value
  if (a && !scrubbing.value) currentTime.value = a.currentTime
}

function onEnded() {
  isPlaying.value = false
  currentTime.value = duration.value
}

function onSeekStart() {
  scrubbing.value = true
}

function onSeekInput(e) {
  currentTime.value = Number(e.target.value)
  const a = audioEl.value
  if (a) a.currentTime = currentTime.value
}

function onSeekEnd() {
  scrubbing.value = false
}

const progressPct = computed(() => {
  if (!duration.value) return 0
  return Math.min(100, (currentTime.value / duration.value) * 100)
})

function fmtTime(t) {
  if (!isFinite(t) || t <= 0) return '00:00'
  const s = Math.floor(t)
  const m = Math.floor(s / 60)
  return String(m).padStart(2, '0') + ':' + String(s % 60).padStart(2, '0')
}

function pickFile() {
  if (fileInput.value) fileInput.value.click()
}

function onInputChange(e) {
  const f = e.target.files && e.target.files[0]
  if (f) setFile(f)
  e.target.value = '' // 允许重复选择同一文件
}

function onDrop(e) {
  dragOver.value = false
  const f = e.dataTransfer.files && e.dataTransfer.files[0]
  if (f) setFile(f)
}

const fileSizeText = computed(() => {
  if (!file.value) return ''
  const s = file.value.size
  return s < 1024 * 1024
    ? (s / 1024).toFixed(1) + ' KB'
    : (s / 1024 / 1024).toFixed(2) + ' MB'
})

async function start() {
  if (!file.value || loading.value) return
  loading.value = true
  error.value = ''
  result.value = null
  try {
    const r = await transcribeFile(file.value, {
      preprocess: preprocess.value,
      model: model.value,
      keep: keep.value,
      source: 'web',
    })
    result.value = r
  } catch (e) {
    error.value = friendlyError(e && e.message)
  } finally {
    loading.value = false
  }
}

// 把后端错误码映射为友好文案（detail 文本含状态码关键字）
function friendlyError(msg) {
  if (!msg) return '识别失败，请重试'
  if (msg.includes('413')) return '文件超过 25MB 上限'
  if (msg.includes('415')) return '格式仅支持 MP3 / WAV'
  if (msg.includes('422')) return '参数非法：预处理级别或来源无效'
  if (msg.includes('503')) return '识别引擎未就绪，请先启动服务'
  if (msg.includes('500')) return '转写失败：音频可能损坏或无法解码'
  if (msg.includes('400')) return '音频解码失败：文件可能已损坏'
  return msg
}

function copyResult() {
  if (result.value && navigator.clipboard) {
    navigator.clipboard.writeText(result.value.text).then(() => {
      copied.value = true
      setTimeout(() => (copied.value = false), 1500)
    })
  }
}

function clearFile() {
  file.value = null
  result.value = null
  error.value = ''
  copied.value = false
  revokeAudio()
}
</script>

<template>
  <div class="card tc-card">
    <div class="card-title">
      <span class="ct"><Icon name="upload" :size="15" /> 上传音频识别</span>
      <span class="hint">上传 MP3 / WAV 转为文字</span>
    </div>

    <!-- 拖放区 / 已选文件 -->
    <div
      class="drop"
      :class="{ over: dragOver, has: !!file }"
      @click="pickFile"
      @dragover.prevent="dragOver = true"
      @dragleave.prevent="dragOver = false"
      @drop.prevent="onDrop"
    >
      <template v-if="!file">
        <Icon name="upload" :size="28" class="drop-ico" />
        <div class="drop-text">点击或拖拽音频到此处</div>
        <div class="drop-sub">支持 MP3 / WAV，单文件 ≤ 25MB</div>
      </template>
      <template v-else>
        <Icon name="waveform" :size="22" class="drop-ico" />
        <div class="file-name">{{ file.name }}</div>
        <div class="file-meta">{{ fileSizeText }} · 已就绪</div>
        <!-- 本地试听播放器：选中文件即可播放，无需等待识别；@click.stop 防止冒泡触发外层拖放区的文件选择 -->
        <div class="player" @click.stop>
          <audio
            ref="audioEl"
            :src="audioUrl"
            preload="metadata"
            @play="onPlay"
            @pause="onPause"
            @loadedmetadata="onMeta"
            @timeupdate="onTime"
            @ended="onEnded"
          ></audio>
          <button class="pp" :class="{ playing: isPlaying }" @click="togglePlay" :title="isPlaying ? '暂停' : '播放'">
            <Icon :name="isPlaying ? 'pause' : 'play'" :size="13" :stroke-width="2.2" />
          </button>
          <input
            class="seek"
            type="range"
            min="0"
            :max="duration || 0"
            step="0.05"
            :value="currentTime"
            :style="{ '--pct': progressPct + '%' }"
            @input="onSeekInput"
            @pointerdown="onSeekStart"
            @pointerup="onSeekEnd"
            @change="onSeekEnd"
            @blur="onSeekEnd"
          />
          <span class="time">{{ fmtTime(currentTime) }} / {{ fmtTime(duration) }}</span>
        </div>
      </template>
      <input ref="fileInput" type="file" accept=".wav,.mp3,audio/*" hidden @change="onInputChange" />
    </div>

    <!-- 操作行 -->
    <div class="row">
      <button class="btn primary" :disabled="!file || loading" @click="start">
        <span v-if="loading" class="spinner"></span>
        {{ loading ? '识别中…' : '开始识别' }}
      </button>
      <button class="btn ghost" :disabled="!file || loading" @click="clearFile">清除</button>
      <button class="link-btn" @click="advanced = !advanced">
        {{ advanced ? '收起高级' : '高级选项' }}
      </button>
    </div>

    <!-- 高级项（可折叠） -->
    <div class="adv" v-show="advanced">
      <div class="field">
        <label>预处理级别</label>
        <div class="seg">
          <button
            v-for="p in preprocessOpts"
            :key="p"
            :class="{ on: preprocess === p }"
            @click="preprocess = p"
          >{{ p }}</button>
        </div>
      </div>
      <div class="field">
        <label>识别模型</label>
        <div class="seg">
          <button
            v-for="m in modelOpts"
            :key="m"
            :class="{ on: model === m }"
            @click="model = m"
          >{{ m }}</button>
        </div>
      </div>
      <div class="field inline">
        <label>留存原始文件</label>
        <input type="checkbox" v-model="keep" />
      </div>
    </div>

    <!-- 错误提示 -->
    <div v-if="error" class="msg err">{{ error }}</div>

    <!-- 识别结果（来自接口返回值，独立于实时转写区） -->
    <div v-if="result" class="result">
      <div class="result-head">
        <span class="ct"><Icon name="check" :size="14" /> 识别结果</span>
        <button class="btn ghost sm" @click="copyResult">
          <Icon name="copy" :size="13" /> {{ copied ? '已复制' : '复制' }}
        </button>
      </div>
      <div class="result-text">{{ result.text }}</div>
      <div class="result-meta">
        时长 {{ (result.duration ?? 0).toFixed(1) }}s · 预处理 {{ result.preprocess_applied }}
      </div>
    </div>
  </div>
</template>

<style scoped>
.tc-card {
  margin-top: var(--gap);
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
.drop {
  border: 1.5px dashed var(--border-strong);
  border-radius: var(--radius-sm);
  background: var(--surface-2);
  padding: 30px 20px;
  text-align: center;
  cursor: pointer;
  transition: all 0.18s;
}
.drop.over,
.drop:hover {
  border-color: var(--accent);
  background: color-mix(in srgb, var(--accent) 7%, transparent);
}
.drop.has {
  border-style: solid;
  cursor: default;
}
.drop-ico {
  color: var(--accent);
  margin: 0 auto 10px;
  display: block;
}
.drop-text {
  font-size: 14px;
  color: var(--text);
}
.drop-sub {
  font-size: 12px;
  color: var(--text-3);
  margin-top: 6px;
}
.file-name {
  font-size: 15px;
  color: var(--text);
  word-break: break-all;
}
.file-meta {
  font-size: 12px;
  color: var(--text-3);
  margin-top: 6px;
}
.player {
  display: flex;
  align-items: center;
  gap: 10px;
  margin-top: 14px;
  padding: 9px 12px;
  background: var(--surface-1);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
}
.pp {
  flex: none;
  width: 30px;
  height: 30px;
  border-radius: 50%;
  border: 1px solid var(--accent);
  background: color-mix(in srgb, var(--accent) 12%, transparent);
  color: var(--accent);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
  transition: all 0.18s;
}
.pp:hover {
  background: color-mix(in srgb, var(--accent) 22%, transparent);
}
.pp.playing {
  background: var(--accent);
  color: #06121a;
}
.seek {
  flex: 1;
  min-width: 0;
  height: 4px;
  appearance: none;
  -webkit-appearance: none;
  background: linear-gradient(to right, var(--accent) var(--pct), var(--border) var(--pct));
  border-radius: 2px;
  cursor: pointer;
  outline: none;
}
.seek::-webkit-slider-thumb {
  appearance: none;
  -webkit-appearance: none;
  width: 12px;
  height: 12px;
  border-radius: 50%;
  background: var(--accent);
  border: 2px solid var(--surface-1);
  box-shadow: 0 0 0 1px var(--accent);
  transition: transform 0.15s;
}
.seek::-webkit-slider-thumb:hover {
  transform: scale(1.15);
}
.seek::-moz-range-thumb {
  width: 12px;
  height: 12px;
  border-radius: 50%;
  background: var(--accent);
  border: 2px solid var(--surface-1);
  box-shadow: 0 0 0 1px var(--accent);
}
.seek::-moz-range-track {
  background: transparent;
}
.time {
  flex: none;
  font-size: 11px;
  color: var(--text-3);
  font-variant-numeric: tabular-nums;
  letter-spacing: 0.3px;
}
.row {
  display: flex;
  gap: 10px;
  align-items: center;
  margin-top: 14px;
}
.link-btn {
  background: none;
  border: none;
  color: var(--accent);
  font-size: 12px;
  cursor: pointer;
  padding: 8px 4px;
}
.link-btn:hover {
  filter: brightness(1.12);
}
.spinner {
  display: inline-block;
  width: 13px;
  height: 13px;
  border: 2px solid color-mix(in srgb, #06121a 40%, transparent);
  border-top-color: #06121a;
  border-radius: 50%;
  animation: spin 0.7s linear infinite;
  margin-right: 6px;
  vertical-align: -2px;
}
@keyframes spin {
  to {
    transform: rotate(360deg);
  }
}
.adv {
  margin-top: 14px;
  max-width: 520px;
}
.field {
  margin-bottom: 14px;
}
.field label {
  display: block;
  font-size: 13px;
  color: var(--text-2);
  margin-bottom: 7px;
  font-weight: 500;
}
.field.inline {
  display: flex;
  align-items: center;
  gap: 10px;
}
.field.inline label {
  margin-bottom: 0;
}
.field input[type='checkbox'] {
  width: 16px;
  height: 16px;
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
.msg {
  font-size: 13px;
  margin-top: 12px;
}
.msg.err {
  color: var(--err);
}
.result {
  margin-top: 16px;
  border-top: 1px solid var(--border);
  padding-top: 14px;
}
.result-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
}
.btn.sm {
  padding: 5px 10px;
  font-size: 12px;
}
.result-text {
  margin-top: 10px;
  font-size: 16px;
  line-height: 1.7;
  color: var(--text);
  white-space: pre-wrap;
  word-break: break-word;
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  padding: 14px 16px;
  min-height: 48px;
}
.result-meta {
  font-size: 12px;
  color: var(--text-3);
  margin-top: 8px;
}
</style>

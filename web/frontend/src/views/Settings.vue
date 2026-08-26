<script setup>
import { ref, onMounted } from 'vue'
import Icon from '../components/Icon.vue'
import { fetchConfig, saveConfig } from '../api.js'

const mic = ref('Realtek HD Audio (默认)')
const lang = ref('中文')
const sensitivity = ref(6)
const autosave = ref('开启')
// 4 项可配置参数（§5：wake_word.* / buffer.pre_trigger_seconds，设置页接线 §7 P1）
const maxListening = ref(15)
const silenceFallback = ref(2)
const cooldown = ref(3)
const preTrigger = ref(3)

const langs = ['中文', 'English', '中英混合']
const saves = ['开启', '关闭']
const micOptions = ['Realtek HD Audio (默认)', 'USB 麦克风', '蓝牙耳机']

const saving = ref(false)
const msg = ref('')
const msgType = ref('') // 'ok' | 'err'

async function load() {
  try {
    const cfg = await fetchConfig()
    if (cfg && typeof cfg === 'object') {
      if (cfg.language) lang.value = cfg.language
      if (cfg.sensitivity != null) sensitivity.value = Number(cfg.sensitivity)
      if (cfg.autosave != null) autosave.value = cfg.autosave ? '开启' : '关闭'
      if (cfg.microphone) mic.value = cfg.microphone
      // 4 项可配置参数（读取 config.wake_word / config.buffer）
      if (cfg.wake_word?.max_listening_seconds != null) maxListening.value = Number(cfg.wake_word.max_listening_seconds)
      if (cfg.wake_word?.silence_fallback_seconds != null) silenceFallback.value = Number(cfg.wake_word.silence_fallback_seconds)
      if (cfg.wake_word?.cooldown_seconds != null) cooldown.value = Number(cfg.wake_word.cooldown_seconds)
      if (cfg.buffer?.pre_trigger_seconds != null) preTrigger.value = Number(cfg.buffer.pre_trigger_seconds)
    }
  } catch {
    /* 无 listener 时使用默认值 */
  }
}

async function save() {
  saving.value = true
  msg.value = ''
  const payload = {
    language: lang.value,
    sensitivity: Number(sensitivity.value),
    autosave: autosave.value === '开启',
    microphone: mic.value,
    // 4 项可配置参数（嵌套键，后端白名单 deep-merge 接受 wake_word/buffer）
    wake_word: {
      max_listening_seconds: Number(maxListening.value),
      silence_fallback_seconds: Number(silenceFallback.value),
      cooldown_seconds: Number(cooldown.value),
    },
    buffer: {
      pre_trigger_seconds: Number(preTrigger.value),
    },
  }
  try {
    const r = await saveConfig(payload)
    if (r && r.success) {
      msg.value = '设置已保存'
      msgType.value = 'ok'
    } else {
      msg.value = (r && r.error) || '保存失败'
      msgType.value = 'err'
    }
  } catch (e) {
    msg.value = '保存失败：' + (e.message || '后端未连接')
    msgType.value = 'err'
  } finally {
    saving.value = false
  }
}

onMounted(load)
</script>

<template>
  <div class="card">
    <div class="card-title">
      <span class="ct"><Icon name="settings" :size="15" /> 系统设置</span>
    </div>

    <div class="field">
      <label>麦克风设备</label>
      <select v-model="mic">
        <option v-for="m in micOptions" :key="m" :value="m">{{ m }}</option>
      </select>
    </div>

    <div class="field">
      <label>识别语言</label>
      <div class="seg">
        <button
          v-for="l in langs"
          :key="l"
          :class="{ on: lang === l }"
          @click="lang = l"
        >
          {{ l }}
        </button>
      </div>
    </div>

    <div class="field">
      <label>唤醒灵敏度（{{ sensitivity }}）</label>
      <input type="range" min="1" max="10" v-model.number="sensitivity" />
      <div class="hint">数值越高越灵敏，过快误触发可适当调低</div>
    </div>

    <div class="field">
      <label>聆听超时（{{ maxListening }}s）</label>
      <input type="range" min="5" max="60" step="1" v-model.number="maxListening" />
      <div class="hint">说话超过此时长强制结束，防背景持续人声（电视/收音机）导致永不回落</div>
    </div>

    <div class="field">
      <label>静音回落（{{ silenceFallback }}s）</label>
      <input type="range" min="0.5" max="5" step="0.5" v-model.number="silenceFallback" />
      <div class="hint">静音多久判定说话结束，越小回落越快、越易误截断</div>
    </div>

    <div class="field">
      <label>唤醒冷却期（{{ cooldown }}s）</label>
      <input type="range" min="0" max="10" step="1" v-model.number="cooldown" />
      <div class="hint">唤醒后忽略重复唤醒的时长，0 表示不启用</div>
    </div>

    <div class="field">
      <label>唤醒前缓冲（{{ preTrigger }}s）</label>
      <input type="range" min="1" max="10" step="1" v-model.number="preTrigger" />
      <div class="hint">唤醒前保留多少音频送给识别，为开头补字</div>
    </div>

    <div class="field">
      <label>自动保存转写文件</label>
      <div class="seg">
        <button
          v-for="s in saves"
          :key="s"
          :class="{ on: autosave === s }"
          @click="autosave = s"
        >
          {{ s }}
        </button>
      </div>
    </div>

    <div class="foot">
      <button class="btn primary" :disabled="saving" @click="save">
        {{ saving ? '保存中…' : '保存设置' }}
      </button>
      <span v-if="msg" class="msg" :class="msgType">{{ msg }}</span>
    </div>
  </div>
</template>

<style scoped>
.ct {
  display: inline-flex;
  align-items: center;
  gap: 7px;
}
.field {
  margin-bottom: 18px;
}
.card {
  max-width: 720px;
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
.hint {
  font-size: 11px;
  color: var(--text-3);
  margin-top: 5px;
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
.msg {
  font-size: 13px;
}
.msg.ok {
  color: var(--ok);
}
.msg.err {
  color: var(--err);
}
</style>

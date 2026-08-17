<script setup>
// 文本输入弹框（暗色科技风，替换原生 window.prompt）
import { ref, watch, nextTick } from 'vue'
import Icon from './Icon.vue'

const props = defineProps({
  visible: Boolean,
  title: { type: String, default: '输入' },
  placeholder: { type: String, default: '' },
  confirmText: { type: String, default: '确定' },
})

const emit = defineEmits(['submit', 'cancel', 'update:visible'])

const val = ref('')
const inputEl = ref(null)

watch(
  () => props.visible,
  (v) => {
    if (v) {
      val.value = ''
      nextTick(() => inputEl.value && inputEl.value.focus())
    }
  }
)

function close() {
  emit('update:visible', false)
  emit('cancel')
}

function submit() {
  const t = val.value.trim()
  if (!t) return
  emit('submit', t)
  emit('update:visible', false)
  val.value = ''
}

function onKey(e) {
  if (e.isComposing) return // 中文输入法组词中不触发提交
  if (e.key === 'Escape') close()
  else if (e.key === 'Enter') submit()
}
</script>

<template>
  <Teleport to="body">
    <transition name="dlg">
      <div
        v-if="visible"
        class="mask"
        tabindex="-1"
        @click.self="close"
        @keydown.esc="onKey"
      >
        <div class="dlg">
          <div class="head">
            <span class="tt"><Icon name="plus" :size="16" /> {{ title }}</span>
          </div>
          <input
            ref="inputEl"
            v-model="val"
            class="ipt"
            :placeholder="placeholder"
            maxlength="20"
            @keydown.enter="onKey"
            @keydown.esc="onKey"
          />
          <div class="foot">
            <button class="btn ghost" @click="close">取消</button>
            <button class="btn primary" :disabled="!val.trim()" @click="submit">
              {{ confirmText }}
            </button>
          </div>
        </div>
      </div>
    </transition>
  </Teleport>
</template>

<style scoped>
.mask {
  position: fixed;
  inset: 0;
  z-index: 1000;
  display: flex;
  align-items: center;
  justify-content: center;
  background: rgba(5, 7, 10, 0.62);
  backdrop-filter: blur(4px);
  outline: none;
}
.dlg {
  width: 360px;
  max-width: calc(100vw - 40px);
  background: var(--surface);
  border: 1px solid var(--border-strong);
  border-radius: var(--radius);
  box-shadow: var(--shadow);
  padding: 20px;
}
.head .tt {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-size: 14px;
  font-weight: 600;
  color: var(--text);
}
.head {
  color: var(--accent);
}
.ipt {
  width: 100%;
  margin-top: 14px;
  padding: 10px 12px;
  background: var(--surface-2);
  border: 1px solid var(--border-strong);
  border-radius: var(--radius-sm);
  color: var(--text);
  font-size: 13px;
  outline: none;
  transition: border-color 0.18s, box-shadow 0.18s;
}
.ipt:focus {
  border-color: var(--accent);
  box-shadow: 0 0 0 3px color-mix(in srgb, var(--accent) 15%, transparent);
}
.ipt::placeholder {
  color: var(--text-3);
}
.foot {
  display: flex;
  justify-content: flex-end;
  gap: 10px;
  margin-top: 18px;
}
.btn:disabled {
  opacity: 0.55;
  cursor: default;
  transform: none;
}
.dlg-enter-active,
.dlg-leave-active {
  transition: opacity 0.18s ease;
}
.dlg-enter-active .dlg,
.dlg-leave-active .dlg {
  transition: transform 0.18s ease, opacity 0.18s ease;
}
.dlg-enter-from,
.dlg-leave-to {
  opacity: 0;
}
.dlg-enter-from .dlg,
.dlg-leave-to .dlg {
  transform: scale(0.96) translateY(8px);
  opacity: 0;
}
</style>

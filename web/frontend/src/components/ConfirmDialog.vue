<script setup>
// 危险操作确认弹框（暗色科技风，替换原生 window.confirm）
import Icon from './Icon.vue'

const props = defineProps({
  visible: Boolean,
  title: { type: String, default: '确认操作' },
  message: { type: String, default: '' },
  confirmText: { type: String, default: '确认' },
  loading: Boolean,
})

const emit = defineEmits(['confirm', 'cancel', 'update:visible'])

function close() {
  if (props.loading) return
  emit('update:visible', false)
  emit('cancel')
}

function onKey(e) {
  if (e.key === 'Escape') close()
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
            <span class="tt"><Icon name="trash" :size="16" /> {{ title }}</span>
          </div>
          <p class="body">{{ message }}</p>
          <div class="foot">
            <button class="btn ghost" :disabled="loading" @click="close">取消</button>
            <button class="btn danger" :disabled="loading" @click="emit('confirm')">
              {{ loading ? '处理中…' : confirmText }}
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
  color: var(--err);
}
.body {
  margin-top: 12px;
  font-size: 13px;
  line-height: 1.7;
  color: var(--text-2);
  word-break: break-all;
}
.foot {
  display: flex;
  justify-content: flex-end;
  gap: 10px;
  margin-top: 18px;
}
.btn.danger {
  background: color-mix(in srgb, var(--err) 14%, transparent);
  color: var(--err);
  border: 1px solid color-mix(in srgb, var(--err) 45%, transparent);
}
.btn.danger:hover {
  background: color-mix(in srgb, var(--err) 26%, transparent);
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

<script setup>
import Icon from './Icon.vue'

const props = defineProps({
  ww: { type: Object, required: true },
  showDelete: { type: Boolean, default: false },
})
const emit = defineEmits(['toggle', 'delete'])

function onToggle(e) {
  emit('toggle', props.ww, e.target.checked)
}
function onDelete() {
  emit('delete', props.ww)
}
</script>

<template>
  <div class="ww-card">
    <div class="top">
      <div class="nm-wrap">
        <div class="nm">{{ ww.name }}</div>
        <div class="py" v-if="ww.py">{{ ww.py }}</div>
      </div>
      <label class="switch">
        <input type="checkbox" :checked="ww.on" @change="onToggle" />
        <span class="sl"></span>
      </label>
    </div>
    <button v-if="showDelete" class="btn ghost del" @click="onDelete">删除</button>
  </div>
</template>

<style scoped>
.ww-card {
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  padding: 12px 13px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  gap: 10px;
  min-height: 76px;
  transition: all 0.18s;
}
.ww-card:hover {
  border-color: var(--border-strong);
  transform: translateY(-2px);
}
.top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}
.nm-wrap {
  min-width: 0;
}
.nm {
  font-size: 14px;
  font-weight: 650;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.py {
  font-size: 11px;
  color: var(--text-3);
  margin-top: 2px;
}
.switch {
  position: relative;
  width: 36px;
  height: 20px;
  flex-shrink: 0;
}
.switch input {
  display: none;
}
.sl {
  position: absolute;
  inset: 0;
  background: var(--border-strong);
  border-radius: 20px;
  cursor: pointer;
  transition: 0.2s;
}
.sl::before {
  content: '';
  position: absolute;
  width: 16px;
  height: 16px;
  border-radius: 50%;
  background: #fff;
  top: 2px;
  left: 2px;
  transition: 0.2s;
}
.switch input:checked + .sl {
  background: var(--accent);
}
.switch input:checked + .sl::before {
  transform: translateX(16px);
}
.del {
  font-size: 12px;
  padding: 5px 10px;
  align-self: flex-start;
}
</style>

<script setup>
import Icon from './Icon.vue'

defineProps({ h: { type: Object, required: true } })
</script>

<template>
  <div class="hrow">
    <div class="ic" :class="h.ok ? 'ok' : 'fail'"><Icon :name="h.ok ? 'check' : 'circleX'" :size="15" /></div>
    <div class="body">
      <div class="t1">{{ h.text }}</div>
      <div class="t2">{{ h.ww }} · {{ h.t }}</div>
    </div>
    <span class="tag" :class="h.ok ? 'ok' : 'fail'">{{ h.ok ? '成功' : '失败' }}</span>
  </div>
</template>

<style scoped>
.hrow {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 12px 4px;
  border-bottom: 1px solid var(--border);
}
.hrow:last-child {
  border-bottom: none;
}
.ic {
  width: 30px;
  height: 30px;
  border-radius: 8px;
  background: var(--surface-2);
  display: grid;
  place-items: center;
  flex-shrink: 0;
  color: var(--text-3);
}
.ic.ok {
  color: var(--ok);
}
.ic.fail {
  color: var(--err);
}
.body {
  flex: 1;
  min-width: 0;
}
.t1 {
  font-size: 14px;
  color: var(--text);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.t2 {
  font-size: 11px;
  color: var(--text-3);
  margin-top: 2px;
}
.tag {
  font-size: 11px;
  padding: 3px 9px;
  border-radius: 10px;
  flex-shrink: 0;
}
.tag.ok {
  color: var(--ok);
  background: color-mix(in srgb, var(--ok) 12%, transparent);
}
.tag.fail {
  color: var(--err);
  background: color-mix(in srgb, var(--err) 12%, transparent);
}
</style>

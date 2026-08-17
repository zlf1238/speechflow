<script setup>
import logo from '../assets/logo.png'

defineProps({ title: String, sub: String })
</script>

<template>
  <header class="topbar">
    <div class="brand">
      <img class="logo" :src="logo" alt="logo" />
      <div class="text">
        <h2>{{ title }}</h2>
        <div class="sub">{{ sub }}</div>
      </div>
    </div>
  </header>
</template>

<style scoped>
.topbar {
  height: 60px;
  flex-shrink: 0;
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0 26px;
  border-bottom: 1px solid var(--border);
  background: var(--bg-soft);
}
.brand {
  display: flex;
  align-items: center;
  gap: 12px;
  min-width: 0;
}
.logo {
  height: 36px;
  width: 36px;
  border-radius: 50%;
  flex: none;
}
.text {
  min-width: 0;
}
h2 {
  font-size: 17px;
  font-weight: 650;
}
.sub {
  font-size: 12px;
  color: var(--text-3);
  margin-top: 2px;
}
</style>

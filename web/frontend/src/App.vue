<script setup>
import TopBar from './components/TopBar.vue'
import Home from './views/Home.vue'
</script>

<template>
  <div class="app">
    <div class="main">
      <TopBar title="智能语音控制台" sub="实时语音唤醒与识别控制台" />
      <div class="content">
        <Home />
      </div>
    </div>
  </div>
</template>

<style scoped>
.app {
  display: flex;
  height: 100%;
}
.main {
  flex: 1;
  display: flex;
  flex-direction: column;
  min-width: 0;
}
.content {
  flex: 1;
  overflow-y: auto;
  padding: 24px 26px 40px;
}
</style>

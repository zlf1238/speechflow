<script setup>
import { ref, onMounted, onUnmounted } from 'vue'
import Icon from './Icon.vue'

const props = defineProps({
  text: { type: String, default: '' },
  listening: { type: Boolean, default: false },
  ww: { type: String, default: '待命中' },
})

/* ── 动态频谱：rAF 驱动，聆听时跳动、待命时平伏 ── */
const BAR_N = 40
const barHeights = ref(Array.from({ length: BAR_N }, () => 6))
let raf = null
let t = 0
let seed = Array.from({ length: BAR_N }, () => Math.random() * Math.PI * 2)

function tick() {
  t += 0.06
  const h = barHeights.value.slice()
  const mid = (BAR_N - 1) / 2
  for (let i = 0; i < BAR_N; i++) {
    let v
    if (props.listening) {
      // 中心高、两边低的包络
      const env = 1 - Math.abs(i - mid) / mid // 1(中心) → 0(边缘)
      const s = (Math.sin(t * 2.2 + seed[i]) * 0.5 + 0.5)
      const n = Math.random() * 0.4
      v = (10 + (s * 0.6 + n) * 78) * (0.3 + env * 0.7)
    } else {
      // 待命：低平、轻微起伏
      const s = (Math.sin(t + seed[i] * 0.6) * 0.5 + 0.5)
      v = 5 + s * 7
    }
    h[i] = Math.max(4, Math.min(100, v))
  }
  barHeights.value = h
  raf = requestAnimationFrame(tick)
}
onMounted(() => {
  raf = requestAnimationFrame(tick)
})
onUnmounted(() => {
  if (raf) cancelAnimationFrame(raf)
})
</script>

<template>
  <div class="card live-card" :class="{ live: listening }">
    <div class="live-head">
      <div class="title-wrap">
        <span class="card-title" style="margin: 0">
          <span class="ct"><Icon name="waveform" :size="16" /> 实时转写</span>
        </span>
        <span class="state" :class="{ on: listening }">
          <i class="dot"></i>{{ listening ? '聆听中' : '待命中' }}
        </span>
      </div>
      <div class="head-actions">
        <slot name="actions" />
      </div>
    </div>

    <div class="flowline" :class="{ show: listening }"></div>

    <div class="live-stage" :class="{ active: listening }">
      <div class="pulse" v-show="listening"></div>
      <div class="waveform">
        <span
          v-for="(h, i) in barHeights"
          :key="i"
          class="bar"
          :style="{ height: h + '%' }"
        ></span>
      </div>
      <div class="live-text" :class="{ glow: listening }">
        <span v-if="!text" class="ph">{{ listening ? '聆听中，请开始说话…' : '唤醒后这里会实时显示识别文字…' }}</span>
        <template v-else>
          {{ text }}<span class="caret"></span>
        </template>
      </div>
    </div>

    <div class="live-foot">
      <span class="ww-tag"><Icon name="mic" :size="13" /> {{ ww }}</span>
      <span class="meta">WebSocket 实时推送</span>
    </div>
  </div>
</template>

<style scoped>
.live-card {
  padding: 0;
  overflow: hidden;
  position: relative;
  border: 1px solid var(--border);
  transition: box-shadow 0.4s ease, border-color 0.4s ease;
}
.live-card.live {
  border-color: color-mix(in srgb, var(--accent) 35%, transparent);
  animation: glowBreath 2.4s ease-in-out infinite;
}
@keyframes glowBreath {
  0%,
  100% {
    box-shadow: 0 0 0 1px color-mix(in srgb, var(--accent) 22%, transparent),
      0 0 22px color-mix(in srgb, var(--accent) 12%, transparent);
  }
  50% {
    box-shadow: 0 0 0 1px color-mix(in srgb, var(--accent) 38%, transparent),
      0 0 40px color-mix(in srgb, var(--accent) 22%, transparent);
  }
}
.live-head {
  padding: 18px 20px 14px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}
.title-wrap {
  display: flex;
  align-items: center;
  gap: 14px;
}
.ct {
  display: inline-flex;
  align-items: center;
  gap: 7px;
}
.state {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
  color: var(--text-3);
  transition: color 0.25s;
}
.state .dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--border-strong);
  transition: all 0.25s;
}
.state.on {
  color: var(--accent);
}
.state.on .dot {
  background: var(--accent);
  box-shadow: 0 0 8px var(--accent);
}
.head-actions {
  display: flex;
  align-items: center;
  gap: 8px;
}
.flowline {
  height: 2px;
  width: 100%;
  background: linear-gradient(
    90deg,
    transparent,
    var(--accent),
    var(--accent-2),
    var(--accent),
    transparent
  );
  background-size: 220% 100%;
  opacity: 0;
  transition: opacity 0.4s;
}
.flowline.show {
  opacity: 1;
  animation: flow 2.2s linear infinite;
}
@keyframes flow {
  0% {
    background-position: 120% 0;
  }
  100% {
    background-position: -120% 0;
  }
}
.live-stage {
  padding: 18px 20px 22px;
  min-height: 190px;
  position: relative;
  background: radial-gradient(
    ellipse at 50% 0%,
    color-mix(in srgb, var(--accent) 8%, transparent),
    transparent 70%
  );
  transition: background 0.4s;
}
.live-stage.active {
  background: radial-gradient(
    ellipse at 50% 0%,
    color-mix(in srgb, var(--accent) 16%, transparent),
    transparent 70%
  );
}
.pulse {
  position: absolute;
  top: 36px;
  left: 50%;
  width: 120px;
  height: 120px;
  border-radius: 50%;
  transform: translate(-50%, -50%);
  background: radial-gradient(circle, color-mix(in srgb, var(--accent) 30%, transparent), transparent 70%);
  animation: pulseRing 2s ease-out infinite;
  pointer-events: none;
}
@keyframes pulseRing {
  0% {
    transform: translate(-50%, -50%) scale(0.5);
    opacity: 0.55;
  }
  100% {
    transform: translate(-50%, -50%) scale(1.8);
    opacity: 0;
  }
}
.waveform {
  display: flex;
  align-items: center;
  gap: 4px;
  height: 60px;
  margin-bottom: 18px;
  position: relative;
  z-index: 1;
}
.bar {
  flex: 1;
  background: linear-gradient(to top, var(--accent-2), var(--accent));
  border-radius: 4px;
  height: 6%;
  box-shadow: 0 0 6px color-mix(in srgb, var(--accent) 45%, transparent);
  transition: height 0.08s linear;
}
.live-text {
  font-size: 20px;
  line-height: 1.7;
  color: var(--text);
  min-height: 64px;
  position: relative;
  z-index: 1;
}
.live-text.glow {
  text-shadow: 0 0 14px color-mix(in srgb, var(--accent) 30%, transparent);
}
.ph {
  color: var(--text-3);
  font-size: 15px;
  font-weight: 400;
}
.caret {
  display: inline-block;
  width: 2px;
  height: 1.1em;
  background: var(--accent);
  margin-left: 2px;
  vertical-align: text-bottom;
  animation: blink 1s step-end infinite;
  box-shadow: 0 0 6px var(--accent);
}
@keyframes blink {
  50% {
    opacity: 0;
  }
}
.live-foot {
  padding: 14px 20px;
  border-top: 1px solid var(--border);
  display: flex;
  align-items: center;
  justify-content: space-between;
}
.ww-tag {
  font-size: 12px;
  color: var(--accent);
  background: color-mix(in srgb, var(--accent) 12%, transparent);
  border: 1px solid color-mix(in srgb, var(--accent) 28%, transparent);
  padding: 4px 12px;
  border-radius: 14px;
}
.meta {
  font-size: 12px;
  color: var(--text-3);
}
</style>

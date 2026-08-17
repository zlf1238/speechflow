import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

// 开发用 dev server；生产构建输出到 ../../static_dist，供 FastAPI 托管
export default defineConfig({
  plugins: [vue()],
  base: './',
  server: {
    host: true,
    port: 5173,
    strictPort: false,
    // 开发态把后端接口与 WebSocket 代理到 FastAPI（默认 127.0.0.1:19531）
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:19531',
        changeOrigin: true,
      },
      '/ws': {
        target: 'ws://127.0.0.1:19531',
        ws: true,
        changeOrigin: true,
      },
    },
  },
  preview: {
    host: true,
    port: 4173,
  },
  build: {
    outDir: '../../static_dist',
    // 不自动清空输出目录：规避本沙箱 safe-delete 对目录清理的拦截；
    // 新构建以内容哈希命名，旧资源残留无害，index.html 自动引用最新版本。
    emptyOutDir: false,
  },
})

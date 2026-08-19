"""单元测试：测试不依赖外部硬件的模块
- RingBuffer（纯算法，仅需 numpy）
- 配置加载（需 pyyaml）
- 日志管理（纯标准库）
"""

import sys
import os
import io
import unittest
import tempfile

# 将项目根目录加入 Python 路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


class TestRingBuffer(unittest.TestCase):
    """环形缓冲区测试"""

    def setUp(self):
        from audio.ring_buffer import RingBuffer
        self.buf = RingBuffer(max_seconds=3, sample_rate=16000)

    def test_初始状态为空(self):
        """刚创建时缓冲区应为空"""
        import numpy as np
        self.assertEqual(len(self.buf), 0)
        self.assertEqual(self.buf.max_seconds, 3)

    def test_写入和读取(self):
        """写入一帧后应能正确读取"""
        import numpy as np
        frame = np.ones(320, dtype=np.int16)  # 20ms @ 16kHz
        self.buf.write(frame)
        result = self.buf.get_last(0.02)
        self.assertEqual(len(result), 320)
        self.assertTrue((result == 1).all())

    def test_读取超过缓冲区容量(self):
        """请求时长超过最大容量时应返回全部数据"""
        import numpy as np
        frame = np.ones(320, dtype=np.int16)
        self.buf.write(frame)
        result = self.buf.get_last(10)  # 请求10秒，但只有20ms数据
        self.assertEqual(len(result), 320)

    def test_覆盖旧数据(self):
        """写满整个缓冲区后，新数据应覆盖最旧数据"""
        import numpy as np
        # 写满 3 秒 + 额外 1 帧
        total_frames = 16000 * 3 // 320 + 1
        for i in range(total_frames):
            frame = np.full(320, i % 256, dtype=np.int16)
            self.buf.write(frame)

        # 读取最近 1 秒
        result = self.buf.get_last(1)
        self.assertEqual(len(result), 16000)
        # 最后写入的值应该是 total_frames - 1
        expected_value = (total_frames - 1) % 256
        self.assertEqual(result[-1], expected_value)

    def test_clear_重置缓冲区(self):
        """clear 后缓冲区应恢复到初始状态"""
        import numpy as np
        frame = np.ones(320, dtype=np.int16)
        self.buf.write(frame)
        self.buf.clear()
        self.assertEqual(len(self.buf), 0)
        # clear 后读取应返回空或全零
        result = self.buf.get_last(0.02)
        self.assertEqual(len(result), 0)


class TestConfig(unittest.TestCase):
    """配置加载测试"""

    def setUp(self):
        self.config_path = os.path.join(os.path.dirname(__file__), "config.yaml")

    def test_加载默认配置(self):
        """加载项目自带的 config.yaml"""
        from utils.config import load_config
        config = load_config(self.config_path)
        self.assertEqual(config["audio"]["sample_rate"], 16000)
        self.assertEqual(config["buffer"]["pre_trigger_seconds"], 3)
        self.assertEqual(config["wake_word"]["threshold"], 0.25)
        self.assertEqual(config["ipc"]["port"], 19530)

    def test_配置文件不存在(self):
        """加载不存在的配置文件应抛出异常"""
        from utils.config import load_config
        with self.assertRaises(FileNotFoundError):
            load_config("non_existent_config.yaml")

    def test_唤醒词模型为空(self):
        """配置中 wake_word.models 为空时应能正常加载（仅警告）"""
        from utils.config import load_config
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write("wake_word:\n  models: []\nsherpa:\n  kws:\n    model_dir: models/kws-zipformer-zh-en\n    keywords_file: models/keywords.txt\n    keywords_threshold: 0.25\n    keywords_score: 1.0\n")
            tmp_path = f.name
        try:
            config = load_config(tmp_path)
            self.assertEqual(config["wake_word"]["models"], [])
        finally:
            os.unlink(tmp_path)


class TestLogger(unittest.TestCase):
    """日志管理测试"""

    def test_创建日志器(self):
        """setup_logger 应正确返回日志器实例"""
        from utils.logger import setup_logger
        import tempfile
        import shutil

        tmpdir = tempfile.mkdtemp()
        config = {
            "logging": {
                "level": "info",
                "max_size_mb": 1,
                "keep_days": 7,
                "directory": tmpdir,
            }
        }
        logger = setup_logger(config)
        self.assertEqual(logger.name, "wakeflow")
        self.assertEqual(logger.level, 20)  # logging.INFO

        # 写入一条日志
        logger.info("测试日志消息")

        # 关闭所有 handler，释放文件句柄
        for h in logger.handlers[:]:
            h.close()
            logger.removeHandler(h)

        shutil.rmtree(tmpdir)


class TestIPC(unittest.TestCase):
    """IPC 服务器测试"""

    def test_启动和停止(self):
        """IPC 服务器应能正常启动和停止"""
        from utils.ipc import IPCServer
        server = IPCServer(port=19531)
        server.start()
        # 停止
        server.stop()
        # 不抛异常就算通过

    def test_广播不抛异常(self):
        """即使没有客户端，广播也不应抛异常"""
        from utils.ipc import IPCServer
        server = IPCServer(port=19532)
        server.start()
        try:
            server.broadcast({"event": "test", "data": "hello"})
        except Exception as e:
            self.fail(f"广播抛出了异常: {e}")
        finally:
            server.stop()



if __name__ == "__main__":
    unittest.main(verbosity=2)

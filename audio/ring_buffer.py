"""环形缓冲区模块：固定大小预分配，无动态内存增长

麦克风数据持续写入环形缓冲区，唤醒命中时取出最近 N 秒音频。
"""

import numpy as np


class RingBuffer:
    """固定大小的环形音频缓冲区

    使用预分配的 numpy 数组，持续写入，新数据覆盖最旧数据。
    """

    def __init__(self, max_seconds: int, sample_rate: int):
        """初始化环形缓冲区

        参数:
            max_seconds: 最大缓存时长（秒）
            sample_rate: 采样率（Hz）
        """
        self.capacity = max_seconds * sample_rate
        self.buffer = np.zeros(self.capacity, dtype=np.int16)
        self._index = 0          # 当前写入位置
        self._is_full = False    # 是否已写满一轮

    @property
    def max_seconds(self) -> int:
        """返回最大缓存秒数"""
        return len(self.buffer) // 16000

    def write(self, samples: np.ndarray):
        """写入音频数据

        参数:
            samples: 一维 int16 numpy 数组
        """
        remaining = len(samples)
        offset = 0

        while remaining > 0:
            space = self.capacity - self._index
            chunk = min(space, remaining)
            self.buffer[self._index:self._index + chunk] = samples[offset:offset + chunk]
            self._index += chunk
            offset += chunk
            remaining -= chunk

            # 写满后回到开头
            if self._index >= self.capacity:
                self._index = 0
                self._is_full = True

    def get_last(self, seconds: float) -> np.ndarray:
        """获取最近 N 秒的音频数据

        参数:
            seconds: 要获取的时长（秒）

        返回:
            int16 numpy 数组
        """
        samples_needed = int(seconds * 16000)

        if not self._is_full and self._index < samples_needed:
            # 缓冲区还没填够，返回已有的全部数据
            return self.buffer[:self._index].copy()

        # 从当前写入位置往前取
        start = self._index - samples_needed
        if start >= 0:
            return self.buffer[start:self._index].copy()
        else:
            # 需要跨过缓冲区尾部
            return np.concatenate([
                self.buffer[start:],
                self.buffer[:self._index],
            ])

    def clear(self):
        """重置缓冲区"""
        self.buffer.fill(0)
        self._index = 0
        self._is_full = False

    def __len__(self) -> int:
        """返回已写入的样本数"""
        return self.capacity if self._is_full else self._index

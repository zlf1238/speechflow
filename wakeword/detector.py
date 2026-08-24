"""唤醒词检测器：使用 sherpa-onnx KeywordSpotter 实现实时中文唤醒词检测

架构：
  1. 每 80ms 音频帧送入 sherpa-onnx KeywordSpotter
  2. 使用 Zipformer Transducer 中英双语模型（kws-zipformer-zh-en-3M-2025-12-20）
  3. 唤醒词通过 keywords.txt 文本文件配置，支持汉字自动转拼音
"""

import json
import logging
import re
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np

_INITIALS = set('bpmfdtnlgkhjqxrzcsyw')
_COMPOUND_INITIALS = {'zh', 'ch', 'sh'}

# 错误提示常量
_ERR_ADD_MODEL = (
    "add_model() 已废弃。新技术栈使用 keywords.txt 文本文件配置唤醒词，\n"
    "请调用 add_keyword_chinese() 添加中文唤醒词，\n"
    "或直接编辑 models/keywords.txt 后调用 reload_keywords()。"
)
_ERR_REMOVE_MODEL = (
    "remove_model() 已废弃。请编辑 models/keywords.txt 删除对应唤醒词，\n"
    "然后调用 reload_keywords() 使配置生效。"
)
_ERR_UPDATE_CLASSIFIER = (
    "update_classifier() 已废弃。sherpa-onnx KWS 无需分类器。"
)

logger = logging.getLogger("wakeword.detector")

# 项目根目录：统一从 utils.paths 引用（目录结构调整只改一处）
from utils.paths import PROJECT_ROOT as ROOT_DIR

# 多音字/专名读音纠正表：pypinyin 默认可能给出错误声调或读音，
# 这里强制覆盖为唤醒词场景下的正确读音。例如"肖"作人名/昵称读第一声 xiāo，
# 但 pypinyin 默认返回第四声 xiào，导致模型监听错误发音而漏检。可按需扩展。
_PINYIN_TONE_OVERRIDES = {
    "肖": "xiāo",
}


class WakeWordDetectorError(Exception):
    """唤醒词检测相关异常"""
    pass


class WakeWordDetector:
    """唤醒词检测器

    使用 sherpa-onnx KeywordSpotter（Zipformer Transducer 中文模型）
    实现自定义中文唤醒词实时检测。唤醒词通过 keywords.txt 文本文件配置，
    添加/删除后调用 reload_keywords() 使配置生效。
    """

    # 固定值常量（普通用户无需调节，已从 config.yaml 移除）
    DEFAULT_THRESHOLD = 0.25     # 检测阈值，越低越灵敏
    DEFAULT_KEYWORDS_SCORE = 1.0  # 关键词 boosting 分数
    DEFAULT_COOLDOWN_SECONDS = 3.0  # 唤醒冷却期（秒）
    DEFAULT_NUM_THREADS = 1  # 推理线程数

    def __init__(
        self,
        model_dir: str,
        keywords_file: str,
        cooldown_seconds: float = None,
        num_threads: int = None,
        threshold: float = None,
    ):
        """初始化检测器

        参数:
            model_dir: KWS 模型目录（包含 encoder/decoder/joiner .onnx 和 tokens.txt）
            keywords_file: 关键词列表文件路径（每行一个唤醒词，UTF-8）
            cooldown_seconds: 唤醒冷却期（秒），默认 3.0（固定值，普通用户无需调节）
            num_threads: 神经网络推理线程数，默认 1
            threshold: 检测阈值（越低越灵敏），默认 DEFAULT_THRESHOLD；
                设置页 sensitivity 经配置映射写入，构造时读取生效
        """
        self.threshold = threshold if threshold is not None else self.DEFAULT_THRESHOLD
        self.keywords_score = self.DEFAULT_KEYWORDS_SCORE
        self.cooldown_seconds = (
            cooldown_seconds if cooldown_seconds is not None
            else self.DEFAULT_COOLDOWN_SECONDS
        )
        self.num_threads = num_threads if num_threads is not None else self.DEFAULT_NUM_THREADS
        self._last_trigger_time = 0.0
        self._frame_counter = 0  # 帧计数器，用于调试日志
        self._lock = threading.Lock()  # 保护 _spotter/_stream 的并发读写

        # 模型文件路径（相对路径按项目根目录解析）
        model_dir = Path(model_dir)
        if not model_dir.is_absolute():
            model_dir = ROOT_DIR / model_dir
        keywords_path = Path(keywords_file)
        if not keywords_path.is_absolute():
            keywords_path = ROOT_DIR / keywords_path

        # 优先使用 fp32 模型（Windows 下 int8 量化版可能有兼容性问题）
        encoder_int8 = model_dir / "encoder-epoch-13-avg-2-chunk-16-left-64.int8.onnx"
        encoder_fp32 = model_dir / "encoder-epoch-13-avg-2-chunk-16-left-64.onnx"
        joiner_int8 = model_dir / "joiner-epoch-13-avg-2-chunk-16-left-64.int8.onnx"
        joiner_fp32 = model_dir / "joiner-epoch-13-avg-2-chunk-16-left-64.onnx"

        self._encoder = str(encoder_fp32 if encoder_fp32.exists() else encoder_int8)
        self._decoder = str(model_dir / "decoder-epoch-13-avg-2-chunk-16-left-64.onnx")
        self._joiner = str(joiner_fp32 if joiner_fp32.exists() else joiner_int8)
        self._tokens = str(model_dir / "tokens.txt")
        self._keywords_file = str(keywords_path)

        # 验证模型文件存在
        for path in [self._encoder, self._decoder, self._joiner, self._tokens, self._keywords_file]:
            if not Path(path).exists():
                raise WakeWordDetectorError(f"模型文件不存在: {path}")

        # 创建 sherpa-onnx KeywordSpotter
        self._create_spotter()

        logger.info("唤醒词检测器初始化完成 (threshold=%.2f, score=%.1f)",
                     self.threshold, self.keywords_score)
        logger.info("模型: %s", model_dir)
        logger.info("关键词: %s", self._keywords_file)

        # 打印 keywords.txt 内容以便调试
        try:
            kw_content = Path(self._keywords_file).read_text(encoding="utf-8").strip()
            logger.info("关键词列表:\n%s", kw_content)
        except Exception as e:
            logger.warning("读取关键词文件失败: %s", e)

    def _create_spotter(self):
        """创建 KeywordSpotter 实例和 stream

        注意：sherpa-onnx 的关键词列表在 KeywordSpotter 构造时从 keywords.txt 读取，
        仅重建 stream（create_stream）不会重新读取文件。因此这里每次都重建整个 spotter，
        使 add/remove 后重新读取最新的 keywords.txt。
        """
        import sherpa_onnx

        try:
            spotter = sherpa_onnx.KeywordSpotter(
                tokens=self._tokens,
                encoder=self._encoder,
                decoder=self._decoder,
                joiner=self._joiner,
                num_threads=self.num_threads,
                max_active_paths=4,
                keywords_file=self._keywords_file,
                keywords_score=self.keywords_score,
                keywords_threshold=self.threshold,
                num_trailing_blanks=1,
                provider="cpu",
            )
        except Exception as e:
            raise WakeWordDetectorError(f"KeywordSpotter 创建失败: {e}")

        stream = spotter.create_stream()
        # 先构建新实例（含 ONNX 加载，较耗时），再在锁内原子替换引用，
        # 避免主循环线程在重建过程中访问到半成品状态。
        with self._lock:
            self._spotter = spotter
            self._stream = stream
        logger.debug("KeywordSpotter 已创建/重建")

    def process(self, audio_frame: np.ndarray) -> Optional[tuple[str, float]]:
        """处理一帧音频，检测唤醒词

        参数:
            audio_frame: int16 numpy 数组，单声道 16kHz

        返回:
            命中时返回 (唤醒词文本, 置信度)；sherpa-onnx KWS 不输出置信度，故第二项为 None。
            未命中返回 None。
        """
        # 冷却期检查
        if time.time() - self._last_trigger_time < self.cooldown_seconds:
            return None

        self._frame_counter += 1

        # 每 1000 帧打印音频 RMS（降频避免 7×24 刷屏；DEBUG 级别）
        if self._frame_counter % 1000 == 0:
            rms = float(np.sqrt(np.mean(audio_frame.astype(np.float32) ** 2)))
            logger.debug("KWS 帧 #%d: RMS=%.1f, 帧长=%d", self._frame_counter, rms, len(audio_frame))

        # sherpa-onnx 期望 float32 且值域 [-1,1]（fbank 要求）：
        #  int16 → 归一化到 [-1,1]；float32 → 仅当超出 [-1,1] 时按 int16 量级归一
        if audio_frame.dtype == np.int16:
            samples = audio_frame.astype(np.float32) / 32768.0
        elif audio_frame.dtype == np.float32:
            if audio_frame.size == 0:
                samples = audio_frame
            elif audio_frame.max() <= 1.0 and audio_frame.min() >= -1.0:
                samples = audio_frame
            else:
                # 兼容"int16 量级的 float"：按 int16 峰值归一
                samples = audio_frame / 32768.0
        else:
            samples = audio_frame.astype(np.float32) / 32768.0
        # 取一份一致的 spotter/stream 引用，避免与 reload_keywords 并发竞争
        with self._lock:
            spotter = self._spotter
            stream = self._stream

        stream.accept_waveform(16000, samples)

        # 解码 + 取结果：必须在 decode_stream 循环内部反复取结果。
        # sherpa-onnx 的 KWS 检测结果是流式瞬时的——命中后需立即 reset_stream 清零；
        # 若在整个解码循环结束后才调一次 get_result，结果早已清空，永远返回空 -> 0 命中。
        while spotter.is_ready(stream):
            spotter.decode_stream(stream)
            result = spotter.get_result(stream)
            if not result:
                continue

            # 兼容不同版本返回类型：
            #  - 1.13.4：返回显示名字符串（如 "周望军"），非 JSON
            #  - 旧版：可能返回 JSON 字符串或 KeywordResult 对象
            if hasattr(result, "keyword"):
                keyword = result.keyword
            elif isinstance(result, str) and result.startswith("{"):
                try:
                    keyword = json.loads(result).get("keyword", "")
                except json.JSONDecodeError:
                    keyword = result
            else:
                keyword = str(result)

            if keyword:
                # sherpa-onnx 的 KeywordResult 只含 keyword/tokens/timestamps/start_time，
                # 没有 score/prob 字段——KWS 是阈值二值触发，库本身不输出任何置信度。
                # 因此这里返回 None，由上层如实标注"按阈值触发"，而不是伪造一个 0-1 数字。
                self._last_trigger_time = time.time()
                logger.info("唤醒词命中: %s (threshold=%.2f)", keyword, self.threshold)
                # 重置 stream 以准备下一次检测
                spotter.reset_stream(stream)
                return (keyword, None)

        return None

    def reload_keywords(self):
        """热加载 keywords.txt

        在用户通过 Web 管理后台添加/删除唤醒词后调用，
        重新创建整个 KeywordSpotter（sherpa-onnx 在构造时读取 keywords.txt），
        使新的关键词立即生效。
        """
        try:
            self._create_spotter()
            logger.info("关键词列表已重新加载: %s", self._keywords_file)
        except Exception as e:
            logger.error("关键词重新加载失败: %s", e)
            raise WakeWordDetectorError(f"关键词重新加载失败: {e}")

    def set_threshold(self, threshold: float):
        """热更新检测阈值（设置页 sensitivity 接线）

        更新 self.threshold 并重建 KeywordSpotter 使其生效
        （sherpa-onnx 阈值在构造时传入，不支持运行时修改）。
        重建期间主循环 process() 通过锁内快照访问 spotter，不会访问半成品。
        """
        threshold = float(threshold)
        if not (0.0 < threshold < 1.0):
            raise ValueError(f"非法阈值: {threshold}（应为 0~1 之间）")
        old = self.threshold
        self.threshold = threshold
        try:
            self._create_spotter()
            logger.info("KWS 阈值已更新: %.3f → %.3f", old, threshold)
        except Exception as e:
            logger.error("KWS 阈值更新失败（重建 spotter 出错）: %s", e)
            raise WakeWordDetectorError(f"KWS 阈值更新失败: {e}")

    # === 废弃接口（保留方法签名，调用时提示用户使用新方式） ===

    def add_model(self, model_path: str):
        """添加唤醒词模型（已废弃）

        新技术栈使用 keywords.txt 文本配置唤醒词，无需加载模型文件。
        请改用 reload_keywords()。
        """
        raise NotImplementedError(
            "add_model() 已废弃。新技术栈使用 keywords.txt 文本文件配置唤醒词，\n"
            "请编辑 models/keywords.txt 后调用 reload_keywords() 使配置生效。"
        )

    def remove_model(self, name: str):
        """移除唤醒词模型（已废弃）

        新技术栈使用 keywords.txt 文本配置唤醒词，无需移除模型文件。
        请编辑 models/keywords.txt 删除对应行后调用 reload_keywords()。
        """
        raise NotImplementedError(
            "remove_model() 已废弃。请编辑 models/keywords.txt 删除对应唤醒词，\n"
            "然后调用 reload_keywords() 使配置生效。"
        )

    def update_classifier(self, name: str, new_clf: object):
        """更新分类器（已废弃）

        sherpa-onnx KWS 无需分类器，所有参数通过 keywords.txt 和阈值配置。
        """
        raise NotImplementedError(
            "update_classifier() 已废弃。sherpa-onnx KWS 无需分类器。"
        )

    # === 保留接口 ===

    def reset_cooldown(self):
        """重置冷却起点（唤醒处理完成后调用）

        处理耗时可能很长，原冷却期可能已过期。
        调用此方法将冷却起点设为当前时间，确保处理完成后不会立即重触发。
        """
        self._last_trigger_time = time.time()
        logger.debug("冷却起点已重置")

    def reset(self):
        """重置检测器状态（唤醒处理完成后调用）

        重置 KWS stream 到初始状态，清除内部缓冲区，
        防止残留特征导致下一次误触发。
        """
        try:
            with self._lock:
                spotter = self._spotter
                stream = self._stream
            spotter.reset_stream(stream)
            logger.debug("KWS stream 已重置")
        except Exception as e:
            logger.warning("KWS stream 重置失败: %s", e)

    # === 新增接口 ===

    def add_keyword_chinese(self, chinese_text: str) -> bool:
        """以汉字添加唤醒词，自动转换为拼音格式并追加到 keywords.txt

        参数:
            chinese_text: 中文唤醒词，如"你好助手"

        返回:
            是否真正新增（已存在则返回 False）

        异常:
            ValueError: 拼音转换失败或唤醒词为空
        """
        keyword_line = chinese_to_keyword_format(chinese_text)
        if not keyword_line:
            raise ValueError(f"唤醒词拼音转换失败: {chinese_text}")

        keywords_path = Path(self._keywords_file)
        # 检查是否已存在（按显示名称去重）
        existing_keywords = set()
        if keywords_path.exists():
            for line in keywords_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                if "@" in line:
                    display = line.split("@", 1)[1].strip()
                    existing_keywords.add(display)

        display_name = chinese_text.strip()
        if display_name in existing_keywords:
            logger.info("唤醒词已存在，跳过: %s", display_name)
            return False

        # 追加到 keywords.txt（newline="\n" 保证 Windows/WSL 都写 LF）
        with keywords_path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(f"\n{keyword_line}")
        logger.info("唤醒词已添加: %s (%s)", display_name, keyword_line)

        # 不再在此处 reload——上层（web/server.py _sync_keywords_file）会统一调用
        # reload_keywords() 完成一次重建，避免一次增删触发两次全量 ONNX 重建。
        return True

    def remove_keyword_chinese(self, chinese_text: str) -> bool:
        """以汉字移除唤醒词

        参数:
            chinese_text: 中文唤醒词，如"你好助手"

        返回:
            是否成功移除
        """
        display_name = chinese_text.strip()
        keywords_path = Path(self._keywords_file)
        if not keywords_path.exists():
            return False

        lines = keywords_path.read_text(encoding="utf-8").splitlines()
        new_lines = []
        removed = False
        for line in lines:
            if "@" in line:
                display = line.split("@", 1)[1].strip()
                if display == display_name:
                    removed = True
                    continue
            new_lines.append(line)

        if removed:
            # newline="\n"：Windows/WSL 统一写 LF，避免 keywords.txt 行尾被来回改写
            keywords_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8", newline="\n")
            # 同 add：reload 统一由上层 _sync_keywords_file 负责，避免双重重建。
            logger.info("唤醒词已移除: %s", display_name)
        else:
            logger.warning("未找到唤醒词: %s", display_name)

        return removed


# === 拼音工具函数 ===

def _split_pinyin(syllable: str) -> tuple[str, str]:
    """将完整拼音拆分为声母和韵母

    参数:
        syllable: 完整拼音，如 'nǐ', 'hǎo', 'zhù'

    返回:
        (声母, 韵母) 元组
    """
    syllable = syllable.strip().lower()

    # 优先匹配复合声母 (zh, ch, sh)
    for compound in _COMPOUND_INITIALS:
        if syllable.startswith(compound):
            # 检查第二个字符是否为声母（即复合声母后还有声母，如 'zhi' → zh + i）
            # 实际处理：zh 后的剩余部分为韵母
            return compound, syllable[len(compound):]

    # 匹配单声母
    if syllable and syllable[0] in _INITIALS:
        return syllable[0], syllable[1:]

    # 无声母（零声母），如 'ài', 'ōu'
    return "", syllable


def chinese_to_keyword_format(chinese_text: str) -> str:
    """将中文文本转换为 sherpa-onnx KWS 关键词格式

    参数:
        chinese_text: 中文文本，如 "你好助手"

    返回:
        KWS 格式字符串，如 "n ǐ h ǎo zh ù sh ǒu @你好助手"
        转换失败返回空字符串
    """
    try:
        from pypinyin import pinyin, Style  # noqa: F401  供 _char_to_tone_syllable 复用
    except ImportError:
        logger.error("pypinyin 未安装，请执行: pip install pypinyin")
        return ""

    # 逐字转换：优先使用读音纠正表，否则用 pypinyin（errors='ignore' 跳过标点/空格）。
    # 逐字处理可避免 pypinyin 对"肖"等多音字返回错误声调，并支持按字覆盖。
    tokens = []
    for ch in chinese_text:
        syllable = _char_to_tone_syllable(ch)
        if not syllable:
            continue
        initial, final = _split_pinyin(syllable)
        if initial:
            tokens.append(initial)
        if final:
            tokens.append(final)

    if not tokens:
        return ""

    keyword_str = " ".join(tokens)
    return f"{keyword_str} @{chinese_text}"


def _char_to_tone_syllable(ch: str) -> str:
    """将单个字符转为带声调拼音音节。

    优先级：读音纠正表 > pypinyin 默认；非汉字（标点/空格等）返回空字符串。
    """
    # 纠正表优先（处理多音字默认声调错误，如"肖"→xiāo）
    if ch in _PINYIN_TONE_OVERRIDES:
        return _PINYIN_TONE_OVERRIDES[ch]
    # 仅对汉字做拼音转换，跳过多音字默认之外的非汉字字符
    if "\u4e00" <= ch <= "\u9fff":
        try:
            from pypinyin import pinyin, Style
            res = pinyin(ch, style=Style.TONE, errors="ignore")
        except Exception as e:
            logger.warning("拼音转换失败: %s (%s)", ch, e)
            return ""
        if res and res[0]:
            return res[0][0]
    return ""

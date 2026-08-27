#!/usr/bin/env python3
"""中文语音识别准确率评测（百炼 Qwen-ASR 参考文本 vs 本项目 sherpa-onnx Paraformer）

流程：
  1) 参考文本（REF）：samples/zh 下每个音频 base64 → 百炼 qwen3-asr-flash
     （OpenAI 兼容 chat/completions），结果缓存 tools/eval_zh_results/refs.json；
  2) 假设文本（HYP）：项目 AudioProcessor.transcribe_bytes（完整文件链路：
     解码→标准化→GTCRN降噪→Paraformer→标点恢复）；
  3) 指标：归一化（去标点/空白、英文小写）后字符级编辑距离 CER = (ins+del+sub)/len(ref)，
     准确率 = 1 - CER。

用法：
  python tools/eval_zh_asr.py --stage ref     # 只获取百炼参考文本（可断点续跑）
  python tools/eval_zh_asr.py --stage asr     # 只跑本地 ASR 并计算指标（需 refs.json）
  python tools/eval_zh_asr.py --stage all     # 全流程
  python tools/eval_zh_asr.py --files 0.wav 1.mp3   # 只处理指定文件（可选）
"""
import argparse
import base64
import json
import logging
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SAMPLES = ROOT / "samples" / "zh"
OUT_DIR = ROOT / "tools" / "eval_zh_results"
REFS_JSON = OUT_DIR / "refs.json"
REPORT_JSON = OUT_DIR / "report.json"

API_KEY = os.environ.get("DASHSCOPE_API_KEY")  # 百炼 API Key（必须经环境变量提供，禁止硬编码）
MODEL_REF = os.environ.get("REF_MODEL", "qwen3-asr-flash")
API_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("eval_zh_asr")

# 需要评测的音频（.png 排除）
AUDIO_SUFFIXES = {".wav", ".mp3"}

# 归一化保留字符：CJK 汉字 + ASCII 字母数字（英文转小写）
_NORM_RE = re.compile(r"[^0-9a-z\u4e00-\u9fff]")


def normalize_text(s: str) -> str:
    """去标点/空白/符号，英文小写，用于公平对比（项目输出带标点、百炼输出也带标点）。"""
    return _NORM_RE.sub("", (s or "").lower())


def levenshtein(a: str, b: str) -> int:
    """字符级编辑距离。"""
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(ref: str, hyp: str) -> float:
    """CER = (ins+del+sub) / len(ref)。"""
    ref_n, hyp_n = normalize_text(ref), normalize_text(hyp)
    if not ref_n:
        return 0.0 if not hyp_n else 1.0
    return levenshtein(ref_n, hyp_n) / len(ref_n)


def audio_files(files: list[str] | None) -> list[Path]:
    if files:
        return [SAMPLES / f for f in files if (SAMPLES / f).exists()]
    return sorted(
        p for p in SAMPLES.iterdir()
        if p.suffix.lower() in AUDIO_SUFFIXES
    )


def mime_of(path: Path) -> str:
    return "audio/mpeg" if path.suffix.lower() == ".mp3" else "audio/wav"


# ---------------------------------------------------------------------------
# 阶段 A：百炼参考文本
# ---------------------------------------------------------------------------
def fetch_ref(path: Path) -> str:
    """调用百炼 qwen3-asr-flash 获取参考文本（带标点）。"""
    import httpx

    if not API_KEY:
        raise RuntimeError("请设置环境变量 DASHSCOPE_API_KEY（百炼 API Key）")
    b64 = base64.b64encode(path.read_bytes()).decode()
    body = {
        "model": MODEL_REF,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "input_audio",
                     "input_audio": {"data": f"data:{mime_of(path)};base64,{b64}",
                                     "format": path.suffix.lower().lstrip(".")}},
                    {"type": "text", "text": ""},
                ],
            }
        ],
    }
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    # WSL 系统代理不可用：trust_env=False 不读环境变量，直连
    with httpx.Client(trust_env=False, timeout=300) as client:
        resp = client.post(API_URL, json=body, headers=headers)
    resp.raise_for_status()
    data = resp.json()
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as e:
        raise RuntimeError(f"响应结构异常: {json.dumps(data, ensure_ascii=False)[:300]}") from e
    if isinstance(content, list):
        content = "".join(
            seg.get("text", "") for seg in content if isinstance(seg, dict)
        )
    return (content or "").strip()


def get_refs(files: list[Path], workers: int = 2) -> dict[str, str]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    refs: dict[str, str] = {}
    if REFS_JSON.exists():
        refs = json.loads(REFS_JSON.read_text(encoding="utf-8"))
    todo = [p for p in files if p.name not in refs]
    logger.info("参考文本缓存 %d 个，待获取 %d 个", len(refs), len(todo))
    if not todo:
        return refs

    def _one(p: Path):
        t0 = time.time()
        for attempt in range(3):
            try:
                text = fetch_ref(p)
                logger.info("[REF] %s 完成 (%.1fs) len=%d", p.name, time.time() - t0, len(text))
                return p.name, text
            except Exception as e:
                logger.warning("[REF] %s 第%d次失败: %s", p.name, attempt + 1, e)
                time.sleep(2 * (attempt + 1))
        return p.name, None

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(_one, p): p for p in todo}
        for fut in as_completed(futures):
            name, text = fut.result()
            if text is None:
                logger.error("[REF] %s 重试后仍失败", name)
                continue
            refs[name] = text
            REFS_JSON.write_text(
                json.dumps(refs, ensure_ascii=False, indent=2), encoding="utf-8"
            )
    return refs


# ---------------------------------------------------------------------------
# 阶段 B：本地 ASR + 指标
# ---------------------------------------------------------------------------
def run_asr_and_eval(files: list[Path], refs: dict[str, str]) -> dict:
    from asr.processor import AudioProcessor

    logger.info("加载 AudioProcessor（paraformer + GTCRN + 标点）...")
    proc = AudioProcessor(
        model_dir=str(ROOT / "models" / "paraformer-zh"),
        denoiser_model=str(ROOT / "models" / "denoiser-gtcrn" / "model.onnx"),
        punct_model_path=str(ROOT / "models" / "punct-zh" / "model.onnx"),
    )

    rows = []
    for p in files:
        raw = p.read_bytes()
        t0 = time.time()
        try:
            result = proc.transcribe_bytes(raw, source="eval")
            hyp = result["text"]
            asr_ok = True
        except Exception as e:
            hyp = ""
            logger.error("[ASR] %s 失败: %s", p.name, e)
            asr_ok = False
        dt = time.time() - t0
        ref = refs.get(p.name, "")
        c = cer(ref, hyp)
        acc = 1.0 - c
        rows.append({
            "file": p.name,
            "duration_s": result.get("duration", 0.0) if asr_ok else 0.0,
            "asr_ok": asr_ok,
            "ref": ref,
            "hyp": hyp,
            "cer": round(c, 4),
            "acc": round(acc, 4),
            "asr_seconds": round(dt, 2),
        })
        logger.info("[ASR] %s 完成 %.1fs CER=%.4f ACC=%.2f%%", p.name, dt, c, acc * 100)

    # 汇总
    valid = [r for r in rows if r["asr_ok"] and r["ref"]]
    summary = {
        "total": len(rows),
        "valid": len(valid),
        "failed_asr": sum(1 for r in rows if not r["asr_ok"]),
        "no_ref": sum(1 for r in rows if not r["ref"]),
    }
    if valid:
        summary["avg_cer"] = round(float(np.mean([r["cer"] for r in valid])), 4)
        summary["avg_acc"] = round(float(np.mean([r["acc"] for r in valid])), 4)
        summary["best"] = min(valid, key=lambda r: r["cer"])["file"]
        summary["worst"] = max(valid, key=lambda r: r["cer"])["file"]
    else:
        summary["avg_cer"] = None
        summary["avg_acc"] = None

    report = {"model_ref": MODEL_REF, "summary": summary, "rows": rows}
    REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("报告已写入 %s", REPORT_JSON)
    return report


def print_report(report: dict):
    s = report["summary"]
    print("\n" + "=" * 78)
    print(f"参考模型: {report['model_ref']}  |  样本总数: {s['total']}  有效: {s['valid']}")
    if s.get("avg_cer") is not None:
        print(f"平均 CER: {s['avg_cer']:.4f}   |   平均准确率: {s['avg_acc']*100:.2f}%")
        print(f"最优: {s['best']}   最差: {s['worst']}")
    print("=" * 78)
    print(f"{'文件':<30s}{'时长(s)':>9s}{'CER':>8s}{'准确率':>9s}")
    print("-" * 78)
    for r in report["rows"]:
        flag = "✗" if not r["asr_ok"] else ""
        print(f"{r['file']:<30s}{r['duration_s']:>9.1f}{r['cer']:>8.4f}{r['acc']*100:>8.2f}% {flag}")
    print("=" * 78)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["ref", "asr", "all"], default="all")
    ap.add_argument("--files", nargs="*", help="只处理指定文件名（默认全部）")
    ap.add_argument("--workers", type=int, default=2, help="百炼并发数")
    args = ap.parse_args()

    files = audio_files(args.files)
    logger.info("待评测音频 %d 个：%s", len(files), ", ".join(p.name for p in files))

    if args.stage in ("ref", "all"):
        refs = get_refs(files, workers=args.workers)
    else:
        refs = json.loads(REFS_JSON.read_text(encoding="utf-8")) if REFS_JSON.exists() else {}
        logger.info("加载缓存参考文本 %d 个", len(refs))

    if args.stage in ("asr", "all"):
        report = run_asr_and_eval(files, refs)
        print_report(report)
    else:
        logger.info("阶段 ref 完成，参考文本已缓存；可运行 --stage asr 继续")


if __name__ == "__main__":
    main()

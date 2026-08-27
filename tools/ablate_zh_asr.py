#!/usr/bin/env python3
"""预处理链路消融评测：标准化(l0) / GTCRN 降噪 / BPF+MEDFILT 增强对 Paraformer int8 的影响

对 samples/zh 每个音频跑 4 条链路（复用 AudioProcessor 内部子步骤，与 test_cer_eval 同法）：
  A. l0                : _normalize_pcm → _recognize                 （baseline，仅标准化）
  B. l0+gtcrn          : _normalize_pcm → GTCRN → _recognize
  C. l0+enhanced       : _normalize_pcm → BPF+MEDFILT → _recognize
  D. l0+gtcrn+enhanced : _normalize_pcm → GTCRN → BPF+MEDFILT → _recognize（完整增强链路）

参考文本：tools/eval_zh_results/refs.json（百炼 qwen3-asr-flash）。
指标：归一化（去标点/英文小写）后字符级 CER；与 l0 相比，Δ<0 为有益、Δ>0 为有害。

用法：
  python tools/ablate_zh_asr.py                 # 全量消融
  python tools/ablate_zh_asr.py --files 0.wav 2.mp3   # 指定文件
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SAMPLES = ROOT / "samples" / "zh"
OUT_DIR = ROOT / "tools" / "eval_zh_results"
REFS_JSON = OUT_DIR / "refs.json"
ABLATION_JSON = OUT_DIR / "ablation.json"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("ablate")

CHAINS = ["l0", "l0+gtcrn", "l0+enhanced", "l0+gtcrn+enhanced"]
AUDIO_SUFFIXES = {".wav", ".mp3"}


def normalize_text(s: str) -> str:
    import re
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]", "", (s or "").lower())


def levenshtein(a: str, b: str) -> int:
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
    ref_n, hyp_n = normalize_text(ref), normalize_text(hyp)
    if not ref_n:
        return 0.0 if not hyp_n else 1.0
    return levenshtein(ref_n, hyp_n) / len(ref_n)


def build_processors():
    from asr.processor import AudioProcessor

    model_dir = str(ROOT / "models" / "paraformer-zh")
    denoiser = str(ROOT / "models" / "denoiser-gtcrn" / "model.onnx")
    logger.info("构造处理器（带/不带降噪各一）...")
    proc_den = AudioProcessor(model_dir=model_dir, denoiser_model=denoiser)
    proc_plain = AudioProcessor(model_dir=model_dir, denoiser_model=None)
    return proc_den, proc_plain


def run_chains(pcm_raw, sr, proc_den, proc_plain) -> dict[str, str]:
    from asr.processor import _normalize_pcm
    from asr.preprocess import enhanced_preprocess

    p, _ = _normalize_pcm(pcm_raw, sr)
    texts = {}
    # A. l0
    texts["l0"] = proc_plain._recognize(p)
    # B. l0+gtcrn
    den = proc_den._denoiser.run(p, 16000)
    d = np.asarray(den.samples, dtype=np.float32)
    texts["l0+gtcrn"] = proc_den._recognize(d)
    # C. l0+enhanced
    e = enhanced_preprocess(p, 16000)
    texts["l0+enhanced"] = proc_plain._recognize(e)
    # D. l0+gtcrn+enhanced
    de = enhanced_preprocess(d, 16000)
    texts["l0+gtcrn+enhanced"] = proc_den._recognize(de)
    return texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="*", help="只处理指定文件名（默认全部）")
    args = ap.parse_args()

    refs = json.loads(REFS_JSON.read_text(encoding="utf-8")) if REFS_JSON.exists() else {}
    logger.info("参考文本 %d 个", len(refs))

    if args.files:
        files = [SAMPLES / f for f in args.files if (SAMPLES / f).exists()]
    else:
        files = sorted(p for p in SAMPLES.iterdir() if p.suffix.lower() in AUDIO_SUFFIXES)

    from asr.processor import _decode_audio
    proc_den, proc_plain = build_processors()

    rows = []
    for p in files:
        raw = p.read_bytes()
        pcm, sr = _decode_audio(raw)
        t0 = time.time()
        texts = run_chains(pcm, sr, proc_den, proc_plain)
        dt = time.time() - t0
        ref = refs.get(p.name, "")
        entry = {"file": p.name, "duration_s": round(len(pcm) / sr, 2),
                 "ref": ref, "texts": texts, "cer": {},
                 "delta_vs_l0": {}, "asr_seconds": round(dt, 2)}
        for chain in CHAINS:
            c = cer(ref, texts[chain])
            entry["cer"][chain] = round(c, 4)
            entry["delta_vs_l0"][chain] = round(c - entry["cer"]["l0"], 4)
        rows.append(entry)
        logger.info("[ABL] %s 完成 %.1fs | l0=%.4f gtcrn=%.4f(+%.3f) enh=%.4f(+%.3f) full=%.4f(+%.3f)",
                    p.name, dt, entry["cer"]["l0"],
                    entry["cer"]["l0+gtcrn"], entry["delta_vs_l0"]["l0+gtcrn"],
                    entry["cer"]["l0+enhanced"], entry["delta_vs_l0"]["l0+enhanced"],
                    entry["cer"]["l0+gtcrn+enhanced"], entry["delta_vs_l0"]["l0+gtcrn+enhanced"])

    # 汇总
    valid = [r for r in rows if r["ref"]]
    summary = {"total": len(rows), "valid": len(valid)}
    for chain in CHAINS:
        cers = [r["cer"][chain] for r in valid]
        summary[f"avg_cer_{chain}"] = round(float(np.mean(cers)), 4)
        summary[f"avg_acc_{chain}"] = round(1.0 - float(np.mean(cers)), 4)
        # vs l0 胜负计数
        better = sum(1 for r in valid if r["delta_vs_l0"][chain] < -1e-9)
        worse = sum(1 for r in valid if r["delta_vs_l0"][chain] > 1e-9)
        same = sum(1 for r in valid if abs(r["delta_vs_l0"][chain]) <= 1e-9)
        summary[f"vs_l0_{chain}"] = {"better": better, "same": same, "worse": worse}

    out = {"chains": CHAINS, "summary": summary, "rows": rows}
    ABLATION_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("结果已写入 %s", ABLATION_JSON)

    # 控制台汇总
    print("\n" + "=" * 90)
    print("预处理链路消融（参考：百炼 qwen3-asr-flash，N=%d 有效样本）" % summary["valid"])
    print("=" * 90)
    print(f"{'链路':<20s}{'平均CER':>10s}{'平均准确率':>12s}   vs l0 (益/平/害)")
    for chain in CHAINS:
        v = summary[f"vs_l0_{chain}"]
        print(f"{chain:<20s}{summary[f'avg_cer_{chain}']:>10.4f}"
              f"{summary[f'avg_acc_{chain}']*100:>11.2f}%   {v['better']}/{v['same']}/{v['worse']}")
    print("=" * 90)
    print(f"{'文件':<30s}{'l0':>8s}{'+gtcrn':>9s}{'+enh':>9s}{'+gtcrn+enh':>12s}")
    for r in sorted(rows, key=lambda x: x["cer"]["l0"]):
        print(f"{r['file']:<30s}{r['cer']['l0']:>8.4f}{r['cer']['l0+gtcrn']:>9.4f}"
              f"{r['cer']['l0+enhanced']:>9.4f}{r['cer']['l0+gtcrn+enhanced']:>12.4f}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""一次性补测脚本（为设计决策提供数据，非产品代码，可丢弃）

补测缺失场景：真实环境噪声（NoiseX-92）下，GTCRN 降噪 / BPF+MEDFILT 增强
对 Paraformer int8 是有益还是有害。

方法（与技术设计 §3.6.6 同款）：
  干净语音 = models/paraformer-zh/test_wavs/（sherpa 官方中文测试音频）
  参考文本 = 百炼 qwen3-asr-flash 对干净语音的识别结果（缓存）
  叠加噪声 = NoiseX-92（babble/factory/white/pink/volvo），SNR 5/10/15dB
  链路     = l0 / l0+gtcrn / l0+enhanced / l0+gtcrn+enhanced（4 条，复用 AudioProcessor 子步骤）

输出：每 噪声×SNR 的 4 链路平均 CER，GTCRN/增强级增量（相对 l0）。
"""
import argparse
import base64
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TEST_WAVS = ROOT / "models" / "paraformer-zh" / "test_wavs"
NOISE_DIR = ROOT / "tools" / "eval_zh_results" / "noise"
OUT_DIR = ROOT / "tools" / "eval_zh_results"
REFS_JSON = OUT_DIR / "refs_testwavs.json"
RESULT_JSON = OUT_DIR / "noise_ablation.json"

CHAINS = ["l0", "l0+gtcrn", "l0+enhanced", "l0+gtcrn+enhanced"]

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("noise_ablate")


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


# ---------------------------------------------------------------------------
# 阶段 1：百炼参考文本（干净 test_wavs）
# ---------------------------------------------------------------------------
def fetch_ref(path: Path) -> str:
    import httpx
    api_key = os.environ.get("DASHSCOPE_API_KEY")  # 百炼 API Key（环境变量提供，禁止硬编码）
    if not api_key:
        raise RuntimeError("请设置环境变量 DASHSCOPE_API_KEY（百炼 API Key）")
    b64 = base64.b64encode(path.read_bytes()).decode()
    body = {
        "model": "qwen3-asr-flash",
        "messages": [{"role": "user", "content": [
            {"type": "input_audio", "input_audio": {"data": f"data:audio/wav;base64,{b64}", "format": "wav"}},
            {"type": "text", "text": ""}]}],
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    with httpx.Client(trust_env=False, timeout=120) as client:
        resp = client.post("https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
                           json=body, headers=headers)
    resp.raise_for_status()
    data = resp.json()
    content = data["choices"][0]["message"]["content"]
    if isinstance(content, list):
        content = "".join(seg.get("text", "") for seg in content if isinstance(seg, dict))
    return (content or "").strip()


def get_refs(files: list[Path]) -> dict[str, str]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    refs = json.loads(REFS_JSON.read_text(encoding="utf-8")) if REFS_JSON.exists() else {}
    for p in files:
        if p.name in refs:
            continue
        for attempt in range(3):
            try:
                refs[p.name] = fetch_ref(p)
                logger.info("[REF] %s: %s", p.name, refs[p.name][:40])
                REFS_JSON.write_text(json.dumps(refs, ensure_ascii=False, indent=2), encoding="utf-8")
                break
            except Exception as e:
                logger.warning("[REF] %s 第%d次失败: %s", p.name, attempt + 1, e)
                time.sleep(2)
    return refs


# ---------------------------------------------------------------------------
# 阶段 2：叠加噪声 + 4 链路识别
# ---------------------------------------------------------------------------
def load_float32(path: Path) -> np.ndarray:
    import miniaudio
    r = miniaudio.decode(path.read_bytes(), sample_rate=16000, nchannels=1,
                         output_format=miniaudio.SampleFormat.SIGNED16)
    return np.array(r.samples, dtype=np.float32) / 32768.0


def add_noise(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    n = len(clean)
    if len(noise) < n:
        noise = np.tile(noise, int(np.ceil(n / len(noise))))[:n]
    else:
        start = int(np.random.default_rng(42).integers(0, len(noise) - n))
        noise = noise[start:start + n]
    sig_rms = float(np.sqrt(np.mean(clean ** 2))) + 1e-12
    noise_rms = sig_rms * 10 ** (-snr_db / 20)
    noise = noise * (noise_rms / (np.sqrt(np.mean(noise ** 2)) + 1e-12))
    out = clean + noise
    peak = np.max(np.abs(out))
    if peak > 1.0:
        out = out / peak * 0.99
    return out.astype(np.float32)


def run_chains(pcm, sr, proc_den, proc_plain) -> dict[str, str]:
    from asr.processor import _normalize_pcm
    from asr.preprocess import enhanced_preprocess
    p, _ = _normalize_pcm(pcm, sr)
    texts = {}
    texts["l0"] = proc_plain._recognize(p)
    den = proc_den._denoiser.run(p, 16000)
    d = np.asarray(den.samples, dtype=np.float32)
    texts["l0+gtcrn"] = proc_den._recognize(d)
    texts["l0+enhanced"] = proc_plain._recognize(enhanced_preprocess(p, 16000))
    texts["l0+gtcrn+enhanced"] = proc_den._recognize(enhanced_preprocess(d, 16000))
    return texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--noises", default="babble,factory1,white,pink,volvo")
    ap.add_argument("--snrs", default="5,10,15")
    ap.add_argument("--refs-only", action="store_true", help="只获取参考文本")
    args = ap.parse_args()

    noises = [n.strip() for n in args.noises.split(",") if n.strip()]
    snrs = [float(s) for s in args.snrs.split(",") if s.strip()]

    clean_files = sorted(TEST_WAVS.glob("*.wav"))
    logger.info("干净语音 %d 个：%s", len(clean_files), ", ".join(p.name for p in clean_files))

    # 参考文本
    refs = get_refs(clean_files)
    if args.refs_only:
        logger.info("参考文本完成，缓存于 %s", REFS_JSON)
        return

    from asr.processor import AudioProcessor, _decode_audio
    proc_den = AudioProcessor(model_dir=str(ROOT / "models" / "paraformer-zh"),
                              denoiser_model=str(ROOT / "models" / "denoiser-gtcrn" / "model.onnx"))
    proc_plain = AudioProcessor(model_dir=str(ROOT / "models" / "paraformer-zh"),
                                denoiser_model=None)

    rows = []  # 每 样本×噪声×SNR 一行
    for cf in clean_files:
        clean, sr = _decode_audio(cf.read_bytes())
        clean_f = clean.astype(np.float32) / 32768.0
        ref = refs.get(cf.name, "")
        for nname in noises:
            np_path = NOISE_DIR / f"{nname}.wav"
            if not np_path.exists():
                logger.warning("噪声缺失: %s", np_path)
                continue
            noise = load_float32(np_path)
            for snr in snrs:
                noisy = add_noise(clean_f, noise, snr)
                texts = run_chains(noisy, 16000, proc_den, proc_plain)
                entry = {"file": cf.name, "noise": nname, "snr": snr, "ref": ref,
                         "cer": {c: round(cer(ref, texts[c]), 4) for c in CHAINS}}
                rows.append(entry)
        logger.info("[NOISE] %s 完成", cf.name)

    # 统计：按 噪声×SNR 汇总 4 链路平均 CER + 增量
    summary = {}
    for nname in noises:
        for snr in snrs:
            sub = [r for r in rows if r["noise"] == nname and r["snr"] == snr]
            if not sub:
                continue
            key = f"{nname}@{snr}dB"
            summary[key] = {}
            for c in CHAINS:
                summary[key][c] = round(float(np.mean([r["cer"][c] for r in sub])), 4)
            summary[key]["delta_gtcrn"] = round(summary[key]["l0+gtcrn"] - summary[key]["l0"], 4)
            summary[key]["delta_enh"] = round(summary[key]["l0+enhanced"] - summary[key]["l0"], 4)
            summary[key]["delta_full"] = round(summary[key]["l0+gtcrn+enhanced"] - summary[key]["l0"], 4)

    out = {"noises": noises, "snrs": snrs, "summary": summary, "rows": rows}
    RESULT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("结果写入 %s", RESULT_JSON)

    print("\n" + "=" * 110)
    print("NoiseX-92 真实噪声 × SNR 消融（N=%d 样本/组合）——CER 平均，增量相对 l0" % len(rows))
    print("=" * 110)
    print(f"{'噪声@SNR':<16s}{'l0':>9s}{'+gtcrn':>10s}{'Δgtcrn':>9s}{'+enh':>9s}{'Δenh':>8s}{'+gtcrn+enh':>13s}{'Δfull':>9s}")
    print("-" * 110)
    for key, v in summary.items():
        print(f"{key:<16s}{v['l0']:>9.4f}{v['l0+gtcrn']:>10.4f}{v['delta_gtcrn']:>+9.4f}"
              f"{v['l0+enhanced']:>9.4f}{v['delta_enh']:>+8.4f}"
              f"{v['l0+gtcrn+enhanced']:>13.4f}{v['delta_full']:>+9.4f}")
    # 总平均
    print("-" * 110)
    for c in CHAINS:
        avg = float(np.mean([r["cer"][c] for r in rows]))
        print(f"全部组合平均 {c:<12s} CER = {avg:.4f}")
    gtcrn_better = sum(1 for r in rows if r["cer"]["l0+gtcrn"] < r["cer"]["l0"] - 1e-9)
    enh_better = sum(1 for r in rows if r["cer"]["l0+enhanced"] < r["cer"]["l0"] - 1e-9)
    print(f"GTCRN 优于 l0 的组合数: {gtcrn_better}/{len(rows)} | 增强级优于 l0: {enh_better}/{len(rows)}")


if __name__ == "__main__":
    main()

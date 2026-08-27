#!/usr/bin/env python3
"""一次性验证脚本（为设计决策提供数据，非产品代码，可丢弃）

验证目标：
  1) 文档 §3.8.3 SNR 判据：SNR < 15dB → 增强链路（l0+gtcrn+enhanced）是否在
     samples/zh 测试集上优于其他选择？
  2) AC-2.7.2 专项：广播/高噪声样本上 enhanced 链路是否优于 standard 链路？
  3) 路由策略对比：auto(SNR判据) vs 全l0 vs 全standard vs 全enhanced vs oracle

输入：tools/eval_zh_results/ablation.json（4 链路 CER）+ samples/zh 音频。
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ABL = ROOT / "tools" / "eval_zh_results" / "ablation.json"
SAMPLES = ROOT / "samples" / "zh"

CHAINS = ["l0", "l0+gtcrn", "l0+enhanced", "l0+gtcrn+enhanced"]


def main():
    from asr.preprocess import estimate_snr_db
    from asr.processor import _decode_audio

    abl = json.loads(ABL.read_text(encoding="utf-8"))
    rows = {r["file"]: r for r in abl["rows"]}

    # 广播/电台类样本（按参考文本内容特征人工标注，供 AC-2.7.2 参考）
    broadcast_like = {
        "8.mp3": "电台频率播报", "4.mp3": "财经播报", "6.mp3": "政策播报",
        "7.mp3": "广播短剧", "10.mp3": "新闻播报", "3.mp3": "美食介绍+歌曲",
    }

    print(f"{'文件':<32s}{'SNR(dB)':>9s}{'auto选链':>10s}{'l0':>8s}{'+gtcrn':>9s}{'+enh':>9s}{'+gtcrn+enh':>12s}{'最优链':>14s}")
    print("-" * 104)

    snr_map, auto_cer, oracle_cer, l0_cer, std_cer, enh_cer = {}, 0.0, 0.0, 0.0, 0.0, 0.0
    n = 0
    ac_ok, ac_total = 0, 0
    for name, r in rows.items():
        if not r["ref"]:
            continue
        pcm, sr = _decode_audio((SAMPLES / name).read_bytes())
        snr = estimate_snr_db(pcm, sr)
        snr_map[name] = snr
        cer = r["cer"]
        auto_chain = "l0+gtcrn+enhanced" if snr < 15.0 else "l0+gtcrn"  # 文档判据
        best = min(CHAINS, key=lambda c: cer[c])
        auto_cer += cer[auto_chain]
        oracle_cer += cer[best]
        l0_cer += cer["l0"]
        std_cer += cer["l0+gtcrn"]
        enh_cer += cer["l0+gtcrn+enhanced"]
        n += 1
        mark = " ←广播类" if name in broadcast_like else ""
        print(f"{name:<32s}{snr:>9.1f}{auto_chain:>10s}{cer['l0']:>8.4f}"
              f"{cer['l0+gtcrn']:>9.4f}{cer['l0+enhanced']:>9.4f}"
              f"{cer['l0+gtcrn+enhanced']:>12.4f}{best:>14s}{mark}")
        # AC-2.7.2：广播类样本 enhanced vs standard（均含 GTCRN，按文档口径）
        if name in broadcast_like:
            ac_total += 1
            if cer["l0+gtcrn+enhanced"] < cer["l0+gtcrn"]:
                ac_ok += 1

    print("-" * 104)
    print(f"\n=== 路由策略对比（N={n}，CER 总和，越低越好）===")
    print(f"auto 判据(SNR<15→enhanced, 否则 standard): {auto_cer:.4f}  (平均 {auto_cer/n:.4f})")
    print(f"全 l0（仅标准化）                      : {l0_cer:.4f}  (平均 {l0_cer/n:.4f})")
    print(f"全 standard（l0+gtcrn）                : {std_cer:.4f}  (平均 {std_cer/n:.4f})")
    print(f"全 enhanced（l0+gtcrn+enhanced）        : {enh_cer:.4f}  (平均 {enh_cer/n:.4f})")
    print(f"oracle 逐样本最优                       : {oracle_cer:.4f}  (平均 {oracle_cer/n:.4f})")
    print(f"\n=== AC-2.7.2 专项（广播类 {ac_ok}/{ac_total} 样本 enhanced < standard）===")
    for name in broadcast_like:
        if name in rows and rows[name]["ref"]:
            c = rows[name]["cer"]
            win = "✓" if c["l0+gtcrn+enhanced"] < c["l0+gtcrn"] else "✗"
            print(f"  {name:<18s}{broadcast_like[name]:<12s} enhanced={c['l0+gtcrn+enhanced']:.4f}"
                  f" standard={c['l0+gtcrn']:.4f} {win}")

    # 判据一致性：SNR<15 样本中，enhanced 是否真的最优？
    low_snr = {k: v for k, v in snr_map.items() if v < 15.0}
    low_best_enh = sum(1 for k in low_snr
                       if min(CHAINS, key=lambda c: rows[k]["cer"][c]) == "l0+gtcrn+enhanced")
    low_best_l0 = sum(1 for k in low_snr
                      if min(CHAINS, key=lambda c: rows[k]["cer"][c]) == "l0")
    print(f"\n=== SNR<15 判据一致性（{len(low_snr)} 个低SNR样本）===")
    print(f"  其中增强链路最优: {low_best_enh} 个，l0 最优: {low_best_l0} 个，其他: {len(low_snr)-low_best_enh-low_best_l0} 个")


if __name__ == "__main__":
    main()

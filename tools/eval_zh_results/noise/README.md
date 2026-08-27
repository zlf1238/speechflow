# NoiseX-92 噪声库（复现用）

本目录存放 `noise_ablate.py` 复现所需的 NoiseX-92 噪声样本
（babble / factory1 / factory2 / white / pink / volvo，16kHz wav）。

- **来源**：https://github.com/speechdnn/Noises 仓库（仅研究用途）
- **体积**：每个约 9.4MB
- **未入库原因**：体积与许可限制——复现时从上述仓库下载放入本目录即可，
  文件名为 `babble.wav` / `factory1.wav` / `factory2.wav` /
  `white.wav` / `pink.wav` / `volvo.wav`。
  `noise_ablate.py` 默认使用 babble/factory1/white/pink/volvo 五种；
  factory2 可通过 `--noises` 参数启用（如 `--noises babble,factory1,factory2,white,pink,volvo`）。

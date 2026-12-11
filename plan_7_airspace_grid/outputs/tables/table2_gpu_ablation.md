# Table 2: KBTP 3D Route-Grid Holdout Multi-Paradigm Forecast & QLoRA Fusion Benchmark

| Model | Dev. (Full) | Dev. (Active) | PR-AUC (Full / Active) | 10-bin ECE | 80% PI Cov. (Act.) | HLN-DM Holm p (Flow / Hazard vs LGBM) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence Baseline | `0.8643` | `2.9815` | `0.0970 / 0.1025` | `0.0007` | `—` | `<0.0001 / 0.131` |
| 3D Panel GLM (FE) | `0.2139` | `0.6400` | `0.1388 / 0.1461` | `0.0004` | `—` | `<0.0001 / 1.000` |
| Calibrated Global LightGBM | `0.2074` | `0.6278` | `0.1334 / 0.1397` | `0.0004` | `—` | `Ref.` |
| 3D ST-GATv2 (1M, 5-seed) | `0.1864` | `0.5914` | `0.1713 / 0.1794` | `0.0002` | `—` | `<0.0001 / 0.145` |
| 3D ST-GATv2 (10M, 5-seed) | `0.1850` | `0.5894` | `0.1845 / 0.1935` | `0.0002` | `11.3%` | `<0.0001 / 0.111` |
| Chronos-2 (120M, Zero-Shot) | `0.3477` | `1.5002` | `—` | `—` | `85.8%` | `<0.0001 / —` |
| LightGBM + Qwen3.8-27B (Zero-Shot) | `—` | `—` | `0.1310 / 0.1373` | `0.0003` | `—` | `— / 1.000` |
| LightGBM + Qwen3.8-27B (QLoRA) | `—` | `—` | `0.1376 / 0.1441` | `0.0003` | `—` | `— / 1.000` |
| Val OOF Meta-Fusion (LGBM + ST-GATv2 + Qwen3.8-27B) | `0.1873` | `0.5887` | `0.1859 / 0.1951` | `0.0001` | `11.3%` | `<0.0001 / 0.107` |

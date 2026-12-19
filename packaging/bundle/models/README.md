# Bundled Universal `.npz` Models

All 6 shipped opponents are **pure-NumPy torch-free universal `(N, H)` models** (`universal_nh_v1`, fp16 quantized, ~`4.0 MiB` each) supporting any table size from `2–10` players and `5–27` cards. No `random` bot is exported in the bundle.

Ratings are jointly calibrated on `2×7` via Probit-MLE (`16,800` seat-swapped CRN games, `beta=100.0`, anchored against internal calibration references `random=0.0` and `F1_40m=265.35`; see [final_6rung_calibration.json](file:///home/amas/.local/src/7g523/artifacts/paper/e6_universal_ladder/final_6rung_calibration.json)).

| File | ID | Label | Steps | `μ` (2×7) | Role |
|---|---|---|---:|---:|---|
| `univ_131k.npz` | `lv1` | `Lv.1 入门` | 131k | 83.0 | Pinned lowest anchor (beginner universal) |
| `univ_393k.npz` | `lv2` | `Lv.2 进阶` | 393k | 160.7 | Early intermediate universal |
| `univ_3m.npz` | `lv3` | `Lv.3 高手` | 3.3M | 218.0 | Mid-tier universal |
| `univ_26m.npz` | `lv4` | `Lv.4 精英` | 26.2M | 251.7 | High-tier universal |
| `univ_98m.npz` | `lv5` | `Lv.5 大师` | 98.3M | 265.3 | Master universal (≈ `F1_40m`) |
| `univ_core_final_150m.npz` | `lv6` | `Lv.6 万象宗师` | 150.0M | 274.6 | Flagship 150M universal model |

To re-export any checkpoint:

```bash
.venv/bin/python tools/export_npz.py \
    --fp16 \
    --input <path/to/checkpoint.pt> \
    --output packaging/bundle/models/<name>.npz
```

# Bundled Universal `.npz` Models

All 6 shipped opponents are **pure-NumPy torch-free universal `(N, H)` models** (`universal_nh_v1`, symmetric per-row `int8` quantized with `float16` row scales, stored uncompressed `ZIP_STORED` at ~`2.18 MiB` each so outer installers like Inno Setup solid LZMA2 and portable `.zip` compress them cleanly to ~`11.1–11.8 MiB` total without double-compression; Web/Desktop UI limits tables to `2–4` players and `5–9` cards). No `random` bot is exported in the bundle.

Ratings are jointly calibrated on `2×7` via Probit-MLE (`16,800` seat-swapped CRN games, `beta=100.0`, anchored against internal calibration references `random=0.0` and `F1_40m=265.35`; see [final_6rung_calibration.json](../../../artifacts/paper/e6_universal_ladder/final_6rung_calibration.json)).

| File | ID | Label | Steps | `μ` (2×7) | Role |
|---|---|---|---:|---:|---|
| `univ_131k.npz` | `lv1` | `Lv.1 入门` | 131k | 81.4 | Pinned lowest anchor (beginner universal) |
| `univ_393k.npz` | `lv2` | `Lv.2 进阶` | 393k | 142.0 | Early intermediate universal |
| `univ_3m.npz` | `lv3` | `Lv.3 高手` | 3.3M | 188.9 | Mid-tier universal |
| `univ_26m.npz` | `lv4` | `Lv.4 精英` | 26.2M | 230.4 | High-tier universal |
| `univ_98m.npz` | `lv5` | `Lv.5 大师` | 98.3M | 248.0 | Master universal (≈ `F1_40m`) |
| `univ_core_final_150m.npz` | `lv6` | `Lv.6 万象宗师` | 150.0M | 256.7 | Flagship 150M universal model |

To re-export any checkpoint directly as `int8` (`ZIP_STORED`):

```bash
.venv/bin/python tools/export_npz.py \
    --int8 --uncompressed \
    --input <path/to/checkpoint.pt> \
    --output packaging/bundle/models/<name>.npz
```

Or repack an existing `.npz` bundle in-place (torch-free):

```bash
.venv/bin/python tools/export_npz.py \
    --int8 --uncompressed \
    --input packaging/bundle/models/<name>.npz \
    --output packaging/bundle/models/<name>.npz
```

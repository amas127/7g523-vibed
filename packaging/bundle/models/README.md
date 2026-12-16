# Bundled AI Models (`fp16` Pure-NumPy `.npz`)

These torch-free `.npz` checkpoints are exported from the active probit-MLE
ladder (`traces/pool10/manifest.json` / `artifacts/mle/f1_csearch_ladder_table.json`)
using `tools/export_npz.py --fp16`:

| File | Level ID | UI Display Name | Probit-MLE μ | Notes |
|---|---|---|---|---|
| *(built-in)* | `lv0` | `Lv.0 随机` | 0.0 | RandomBot anchor |
| `lvl1.npz` | `lv1` | `Lv.1 入门` | 81.6 | Early training rung |
| `lvl2.npz` | `lv2` | `Lv.2 初级` | 108.0 | Mid-early rung |
| `lvl3.npz` | `lv3` | `Lv.3 中级` | 122.0 | Intermediate rung |
| `lvl4.npz` | `lv4` | `Lv.4 进阶` | 169.1 | Classic top ladder rung |
| `bres221_9M.npz` | `lv5` | `Lv.5 高手` | 197.9 | Bottleneck ResNet + outcome head |
| `F1_actcond_h512_40m.npz` | `lv6` | `Lv.6 大师` | 265.4 | Flagship ActCond h512 model (raw) |
| `F1_actcond_h512_40m.npz` | `lv7` | `Lv.7 地狱` | 272.0 | ActCond h512 + C99 Expectimax & exact endgame |

To refresh or add a model later:

```bash
uv run --group train python tools/export_npz.py --fp16 \
    --input runs/<run>/agent.pt \
    --output packaging/bundle/models/<name>.npz
```

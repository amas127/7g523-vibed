# Bundled AI Models (`fp16` Pure-NumPy `.npz`)

These torch-free `.npz` checkpoints are exported from the active probit-MLE
ladder (`traces/pool10/manifest.json` / `artifacts/mle/f1_csearch_ladder_table.json`)
using `tools/export_npz.py --fp16`:

| File | Ladder ID | Probit-MLE μ | Notes |
|---|---|---|---|
| `lvl1.npz` | `lvl1` | 81.6 | Early training rung |
| `lvl2.npz` | `lvl2` | 108.0 | Mid-early rung |
| `lvl3.npz` | `lvl3` | 122.0 | Intermediate rung |
| `lvl4.npz` | `lvl4` | 169.1 | Classic top ladder rung |
| `bres221_9M.npz` | `bres221_9M` | 197.9 | Bottleneck ResNet + outcome head |
| `F1_actcond_h512_40m.npz` | `F1_actcond_h512_40m` / `search_F1_actcond_h512_40m` | 265.4 (raw) / 272.0 (C99 search) | Flagship ActCond h512 model |

To refresh or add a model later:

```bash
uv run --group train python tools/export_npz.py --fp16 \
    --input runs/<run>/agent.pt \
    --output packaging/bundle/models/<name>.npz
```

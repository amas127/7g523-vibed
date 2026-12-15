# Bundled AI Models (Placeholder)

This folder holds the pure-NumPy `.npz` checkpoints shipped inside the desktop
installer. It is intentionally empty for now so the installer template stays
lightweight while AI models are still being iterated on.

## Adding AI Models Later

1. Export any PyTorch `.pt` checkpoint to a compact, torch-free `.npz` file
   (use `--fp16` to roughly halve model size with negligible accuracy impact):

   ```bash
   uv run --group train python tools/export_npz.py \
       --input runs/innov_exp/F1_actcond_h512_40m__1__1797328958/agent.pt \
       --output packaging/bundle/models/master.npz \
       --fp16
   ```

2. Register each exported model in `packaging/bundle/manifest.json` under both
   `"levels"` and `"subjects"` using a path relative to `packaging/bundle/`:

   ```json
   {
     "version": 1,
     "rules_id": "2e36dbea44893696",
     "num_players": 2,
     "anchors": [{ "id": "random", "mu": 0.0 }],
     "levels": {
       "random": 0.0,
       "easy": 90.0,
       "hard": 185.0,
       "master": 325.0
     },
     "subjects": [
       { "id": "random", "spec": "random", "mu": 0.0, "sigma": 0.0 },
       { "id": "easy", "spec": "ckpt:models/easy.npz", "mu": 90.0, "sigma": 5.0 },
       { "id": "hard", "spec": "ckpt:models/hard.npz", "mu": 185.0, "sigma": 5.0 },
       { "id": "master", "spec": "ckpt:models/master.npz", "mu": 325.0, "sigma": 8.0 }
     ]
   }
   ```

3. Optionally copy a fitted trace prior to `packaging/bundle/prior.json` if you
   want placement mode to enable the trace prior by default.

4. Any `.npz` file placed in `models/` is also automatically discovered in
   free-play mode even if it is not listed in `manifest.json`.

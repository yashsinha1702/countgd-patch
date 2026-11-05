# Server snapshot (2026-11-05)

Code copied from the lab server (192.168.31.3, ~/CountGD) before a laptop repair.

- Top-level `*.py`: engine / main / inference variants, visualisers, prediction scripts
- `models_inference/GroundingDINO/`: model variants (converged*, scale*, memory, etc.)
- `util/`: utilities (`util/GroundingDINO` is an unmodified clone of IDEA-Research/GroundingDINO)
- `runs/{dec21,october21,t83}/`: configs and logs for those training runs
- `annotation_FSC147_384_refined_12mar.json`: refined FSC-147 annotations

Not in git (kept on the ESD-USB drive under `countgd_server_backup/`):
checkpoints (`*.pth`) for dec21 / october21 / t83, the refinement visualisation folders,
and the `model_predictions*.json` files.
